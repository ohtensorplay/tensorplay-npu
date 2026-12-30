// Convolution, pooling and embedding through the Ascend operator library.

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "Utils.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

// -- conv2d -----------------------------------------------------------------

const OpApi& convolution_api() {
    static const OpApi api("aclnnConvolution");
    return api;
}

// Cube math mode for convolutions (matches matmul_cube_math_type policy:
// default 0 = KEEP_DTYPE for strict FP32 accuracy; opt-in HF32 via
// TP_NPU_CONV_ALLOW_HF32=1 or TP_NPU_CUBE_MATH_TYPE=<0..4>).
int8_t conv_cube_math_type(DType dtype) {
    if (dtype != DType::Float32) return 0;
    static const int8_t fp32_mode = []() -> int8_t {
        if (const char* explicit_mode = std::getenv("TP_NPU_CUBE_MATH_TYPE")) {
            if (*explicit_mode != '\0') {
                const int val = std::atoi(explicit_mode);
                if (val >= 0 && val <= 4) return static_cast<int8_t>(val);
            }
        }
        if (const char* hf32 = std::getenv("TP_NPU_CONV_ALLOW_HF32")) {
            if (hf32[0] == '1' || hf32[0] == 't' || hf32[0] == 'T') return 1;
        }
        return 0;
    }();
    return fp32_mode;
}

Tensor align_conv_bias(const Tensor& bias, DType dtype) {
    if (!bias.defined()) return bias;
    Tensor b = bias.dtype() == dtype ? bias : cast_on_device(bias, dtype);
    return b.is_contiguous() ? b : contiguous_on_device(b);
}

Tensor conv_grad_bias_fast(const Tensor& grad_output) {
    std::vector<int64_t> dims;
    dims.reserve(static_cast<size_t>(grad_output.dim() - 1));
    dims.push_back(0);
    for (int64_t d = 2; d < grad_output.dim(); ++d) dims.push_back(d);
    return grad_output.sum(dims, /*keepdim=*/false);
}

Tensor conv2d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || input.dtype() != weight.dtype() ||
        (bias.defined() && !bias.device().is_privateuse1()) ||
        input.dim() != 4 || weight.dim() != 4 ||
        has_negative_stride(input) || has_negative_stride(weight) ||
        !convolution_api().valid()) {
        return cpu_fallback::Kernel<"conv2d", sig::conv2d>::call(input, weight, bias, stride,
                                                                  padding, dilation, groups);
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const int64_t N = input.sizes()[0];
    const int64_t C_in = input.sizes()[1];
    const int64_t H_in = input.sizes()[2];
    const int64_t W_in = input.sizes()[3];
    const int64_t C_out = weight.sizes()[0];
    const int64_t kH = weight.sizes()[2];
    const int64_t kW = weight.sizes()[3];
    const int64_t sH = stride.empty() ? 1 : stride[0];
    const int64_t sW = stride.size() > 1 ? stride[1] : sH;
    const int64_t pH = padding.empty() ? 0 : padding[0];
    const int64_t pW = padding.size() > 1 ? padding[1] : pH;
    const int64_t dH = dilation.empty() ? 1 : dilation[0];
    const int64_t dW = dilation.size() > 1 ? dilation[1] : dH;
    const int64_t H_out = (H_in + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
    const int64_t W_out = (W_in + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
    const std::vector<int64_t> out_shape = {N, C_out, H_out, W_out};
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor b_aligned = align_conv_bias(bias, dtype);
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCHW);
    const AclMaybeTensorRef br = args.maybe_tensor(b_aligned);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>{1, 1} : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>{0, 0} : padding);
    const AclIntArrayRef dilr = args.ints(dilation.empty() ? std::vector<int64_t>{1, 1} : dilation);
    const AclIntArrayRef outpr = args.ints({0, 0});
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    convolution_api().run(index, ir, wr, br, strr, padr, dilr, false, outpr, groups, outr,
                          conv_cube_math_type(dtype));
    return out;
}

// The fused spelling is the convolution followed by the rectifier, so the
// device path chains the two operators and keeps a missing bias undefined.
Tensor conv2d_relu_kernel(const Tensor& input, const Tensor& weight,
                          const std::optional<Tensor>& bias,
                          const std::vector<int64_t>& stride,
                          const std::vector<int64_t>& padding,
                          const std::vector<int64_t>& dilation, int64_t groups) {
    auto host = [&] {
        return cpu_fallback::Kernel<"conv2d_relu", sig::conv2d_relu>::call(
            input, weight, bias, stride, padding, dilation, groups);
    };
    const Tensor b = bias.has_value() && bias->defined() ? *bias : Tensor();
    Tensor conv = conv2d_kernel(input, weight, b, stride, padding, dilation, groups);
    if (!conv.device().is_privateuse1()) return host();
    Tensor out = conv.relu();
    return out.device().is_privateuse1() ? out : host();
}

// -- deformable conv2d ------------------------------------------------------

const OpApi& deform_conv2d_api() {
    static const OpApi api("aclnnDeformableConv2d");
    return api;
}

// The launch describes a planar four-axis operand, so the per-axis geometry it
// takes carries one entry for each axis: the two batch axes are always dense
// and unpadded, while the trailing pair comes from the operator arguments.
std::vector<int64_t> planar_geometry(const std::vector<int64_t>& values) {
    const int64_t h = values.empty() ? 1 : values[0];
    const int64_t w = values.size() > 1 ? values[1] : h;
    return {1, 1, h, w};
}

// Pack interleaved TensorPlay offsets [N, 2*G*K, H, W] (dy, dx pairs) and
// optional modulation mask [N, G*K, H, W] into CANN aclnnDeformableConv2d's
// modulated layout [N, 3*G*K, H, W] = cat([offset_x, offset_y, mask], dim=1).
Tensor pack_deform_offset_mask(const Tensor& offset, const Tensor& mask, bool use_mask,
                               int64_t N, int64_t G, int64_t K, int64_t H_out, int64_t W_out,
                               DType dtype, int index) {
    const Tensor off_c = offset.is_contiguous() ? offset : contiguous_on_device(offset);
    const Tensor pairs = off_c.view({N, G * K, 2, H_out, W_out});
    const Tensor off_y = pairs.select(2, 0).contiguous();
    const Tensor off_x = pairs.select(2, 1).contiguous();
    Tensor mask_t;
    if (use_mask) {
        mask_t = mask.dtype() == dtype ? mask : cast_on_device(mask, dtype);
        if (!mask_t.is_contiguous()) mask_t = contiguous_on_device(mask_t);
    } else {
        mask_t = empty_on({N, G * K, H_out, W_out}, dtype, index);
        mask_t.fill_(Scalar(1.0));
    }
    return Tensor::cat({off_x, off_y, mask_t}, 1);
}

Tensor deform_conv2d_kernel(const Tensor& input, const Tensor& weight, const Tensor& offset,
                            const Tensor& mask, const std::optional<Tensor>& bias,
                            const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& dilation, int64_t groups,
                            int64_t offset_groups, bool use_mask) {
    auto host = [&] {
        return cpu_fallback::Kernel<"deform_conv2d", sig::deform_conv2d>::call(
            input, weight, offset, mask, bias, stride, padding, dilation, groups, offset_groups,
            use_mask);
    };
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1() ||
        !offset.device().is_privateuse1() ||
        (use_mask && (!mask.defined() || !mask.device().is_privateuse1() ||
                      !is_native_float(mask.dtype()) || mask.dim() != 4 ||
                      has_negative_stride(mask))) ||
        (bias.has_value() && bias->defined() && !bias->device().is_privateuse1()) ||
        !is_native_float(input.dtype()) || input.dtype() != weight.dtype() ||
        input.dtype() != offset.dtype() || input.dim() != 4 || weight.dim() != 4 ||
        offset.dim() != 4 || has_negative_stride(input) || has_negative_stride(weight) ||
        has_negative_stride(offset) || !deform_conv2d_api().valid()) {
        return host();
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const int64_t N = input.sizes()[0];
    const int64_t C_in = input.sizes()[1];
    const int64_t C_out = weight.sizes()[0];
    const int64_t kH = weight.sizes()[2];
    const int64_t kW = weight.sizes()[3];
    const int64_t H_out = offset.sizes()[2];
    const int64_t W_out = offset.sizes()[3];
    if (weight.sizes()[1] * groups != C_in || offset.sizes()[1] != offset_groups * 2 * kH * kW ||
        (use_mask && mask.sizes()[1] != offset_groups * kH * kW)) {
        return host();
    }
    const std::vector<int64_t> out_shape = {N, C_out, H_out, W_out};
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor packed_offset = pack_deform_offset_mask(
        offset, mask, use_mask, N, offset_groups, kH * kW, H_out, W_out, dtype, index);
    const std::optional<Tensor> b_opt =
        (bias.has_value() && bias->defined())
            ? std::optional<Tensor>(align_conv_bias(*bias, dtype))
            : std::nullopt;
    const std::vector<int64_t> deformed_shape = {N, C_in, H_out * kH, W_out * kW};
    Tensor deformed = empty_on(deformed_shape, dtype, index);
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCHW);
    const AclTensorRef ofr = args.tensor_format(packed_offset, ACL_FORMAT_NCHW);
    const AclMaybeTensorRef br = args.maybe_tensor(b_opt);
    const AclIntArrayRef ksr = args.ints({kH, kW});
    const AclIntArrayRef strr = args.ints(planar_geometry(stride));
    const AclIntArrayRef padr = args.ints(
        {padding.empty() ? 0 : padding[0], padding.empty() ? 0 : padding[0],
         padding.size() > 1 ? padding[1] : (padding.empty() ? 0 : padding[0]),
         padding.size() > 1 ? padding[1] : (padding.empty() ? 0 : padding[0])});
    const AclIntArrayRef dilr = args.ints(planar_geometry(dilation));
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    const AclTensorRef defr = args.tensor_format(deformed, ACL_FORMAT_NCHW);
    deform_conv2d_api().run(index, ir, wr, ofr, br, ksr, strr, padr, dilr, groups, offset_groups,
                            true, outr, defr);
    return out;
}

// -- deformable conv2d backward --------------------------------------------

const OpApi& deform_conv2d_backward_api() {
    static const OpApi api("aclnnDeformableConv2dBackward");
    return api;
}

// The backward reads the deformable offsets the forward computes, so the
// spelling that keeps the forward's second output recomputes it here and
// hands it over rather than carrying it through a separate schema operand.
std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor> deform_conv2d_backward_kernel(
        const Tensor& grad_output, const Tensor& input, const Tensor& weight,
        const Tensor& offset, const Tensor& mask, const std::optional<Tensor>& bias,
        const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
        const std::vector<int64_t>& dilation, int64_t groups, int64_t offset_groups,
        bool use_mask, const std::vector<bool>& output_mask) {
    auto host = [&] {
        return cpu_fallback::Kernel<"deform_conv2d_backward", sig::deform_conv2d_backward>::call(
            grad_output, input, weight, offset, mask, bias, stride, padding, dilation,
            groups, offset_groups, use_mask, output_mask);
    };
    if (!grad_output.device().is_privateuse1() || !input.device().is_privateuse1() ||
        !weight.device().is_privateuse1() || !offset.device().is_privateuse1() ||
        (use_mask && (!mask.defined() || !mask.device().is_privateuse1() ||
                      !is_native_float(mask.dtype()) || mask.dim() != 4 ||
                      has_negative_stride(mask))) ||
        (bias.has_value() && bias->defined() && !bias->device().is_privateuse1()) ||
        !is_native_float(input.dtype()) || grad_output.dtype() != input.dtype() ||
        input.dtype() != weight.dtype() || input.dtype() != offset.dtype() ||
        grad_output.dim() != 4 || input.dim() != 4 || weight.dim() != 4 || offset.dim() != 4 ||
        has_negative_stride(grad_output) || has_negative_stride(input) ||
        has_negative_stride(weight) || has_negative_stride(offset) ||
        output_mask.size() != 5 ||
        !deform_conv2d_backward_api().valid() || !deform_conv2d_api().valid()) {
        return host();
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const int64_t N = input.sizes()[0];
    const int64_t C_in = input.sizes()[1];
    const int64_t C_out = weight.sizes()[0];
    const int64_t kH = weight.sizes()[2];
    const int64_t kW = weight.sizes()[3];
    const int64_t H_out = offset.sizes()[2];
    const int64_t W_out = offset.sizes()[3];
    const int64_t GK = offset_groups * kH * kW;
    if (weight.sizes()[1] * groups != C_in || offset.sizes()[1] != 2 * GK ||
        (use_mask && mask.sizes()[1] != GK)) {
        return host();
    }
    const Tensor packed_offset = pack_deform_offset_mask(
        offset, mask, use_mask, N, offset_groups, kH * kW, H_out, W_out, dtype, index);
    const std::optional<Tensor> b_opt =
        (bias.has_value() && bias->defined())
            ? std::optional<Tensor>(align_conv_bias(*bias, dtype))
            : std::nullopt;
    const std::vector<int64_t> conv_shape = {N, C_out, H_out, W_out};
    Tensor conv = empty_on(conv_shape, dtype, index);
    const std::vector<int64_t> offset_out_shape = {N, C_in, H_out * kH, W_out * kW};
    Tensor offset_out = empty_on(offset_out_shape, dtype, index);
    const std::vector<int64_t> grad_input_shape(input.sizes().begin(), input.sizes().end());
    Tensor grad_input = empty_on(grad_input_shape, dtype, index);
    const std::vector<int64_t> grad_weight_shape(weight.sizes().begin(), weight.sizes().end());
    Tensor grad_weight = empty_on(grad_weight_shape, dtype, index);
    Tensor grad_packed_offset = empty_on({N, 3 * GK, H_out, W_out}, dtype, index);
    Tensor grad_bias = empty_on({C_out}, dtype, index);
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclTensorRef gr = args.tensor_format(grad_output, ACL_FORMAT_NCHW);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCHW);
    const AclTensorRef ofr = args.tensor_format(packed_offset, ACL_FORMAT_NCHW);
    const AclMaybeTensorRef br = args.maybe_tensor(b_opt);
    const AclIntArrayRef ksr = args.ints({kH, kW});
    const AclIntArrayRef strr = args.ints(planar_geometry(stride));
    const AclIntArrayRef padr = args.ints(
        {padding.empty() ? 0 : padding[0], padding.empty() ? 0 : padding[0],
         padding.size() > 1 ? padding[1] : (padding.empty() ? 0 : padding[0]),
         padding.size() > 1 ? padding[1] : (padding.empty() ? 0 : padding[0])});
    const AclIntArrayRef dilr = args.ints(planar_geometry(dilation));
    const AclTensorRef convr = args.tensor_format(conv, ACL_FORMAT_NCHW);
    const AclTensorRef ofor = args.tensor_format(offset_out, ACL_FORMAT_NCHW);
    const AclTensorRef gir = args.tensor_format(grad_input, ACL_FORMAT_NCHW);
    const AclTensorRef gwr = args.tensor_format(grad_weight, ACL_FORMAT_NCHW);
    const AclTensorRef gofr = args.tensor_format(grad_packed_offset, ACL_FORMAT_NCHW);
    const AclTensorRef gbr = args.tensor_format(grad_bias, ACL_FORMAT_ND);
    static std::atomic<bool> bwd_soc_unsupported{false};
    if (bwd_soc_unsupported.load(std::memory_order_relaxed)) {
        return host();
    }
    try {
        deform_conv2d_api().run(index, ir, wr, ofr, br, ksr, strr, padr, dilr,
                                groups, offset_groups, true, convr, ofor);
        deform_conv2d_backward_api().run(index, ir, gr, ofor, wr, ofr, ksr, strr, padr, dilr,
                                         groups, offset_groups, true, gir, gwr, gofr, gbr);
    } catch (const std::exception&) {
        bwd_soc_unsupported.store(true, std::memory_order_relaxed);
        return host();
    }
    const Tensor grad_x = grad_packed_offset.narrow(1, 0, GK);
    const Tensor grad_y = grad_packed_offset.narrow(1, GK, GK);
    Tensor grad_offset = Tensor::stack({grad_y, grad_x}, 2).reshape({N, 2 * GK, H_out, W_out});
    Tensor grad_mask = grad_packed_offset.narrow(1, 2 * GK, GK).contiguous();
    return std::make_tuple(grad_input, grad_weight, grad_offset, grad_mask, grad_bias);
}

// -- depthwise conv2d -------------------------------------------------------

// One filter run per input channel, so the weight keeps a singleton input
// axis and the kernel extent travels as its own argument.  The descriptor has
// no empty-bias form, so a missing bias is materialised as zeros.
Tensor conv_depthwise2d_kernel(const Tensor& self, const Tensor& weight,
                               const std::vector<int64_t>& kernel_size,
                               const std::optional<Tensor>& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation) {
    static const OpApi api("aclnnConvDepthwise2d");
    const bool has_bias = bias.has_value() && bias->defined();
    const bool native = self.device().is_privateuse1() && weight.device().is_privateuse1() &&
                        is_native_float(self.dtype()) && self.dtype() == weight.dtype() &&
                        (!has_bias || (bias->device().is_privateuse1() &&
                                       bias->dtype() == self.dtype())) &&
                        self.dim() == 4 && weight.dim() == 4 && weight.sizes()[1] == 1 &&
                        self.sizes()[1] > 0 && self.sizes()[1] == weight.sizes()[0] &&
                        kernel_size.size() == 2 && !has_negative_stride(self) &&
                        !has_negative_stride(weight) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"_conv_depthwise2d", sig::_conv_depthwise2d>::call(
            self, weight, kernel_size, bias, stride, padding, dilation);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const int64_t N = self.sizes()[0];
    const int64_t C = self.sizes()[1];
    const int64_t H_in = self.sizes()[2];
    const int64_t W_in = self.sizes()[3];
    const int64_t kH = weight.sizes()[2];
    const int64_t kW = weight.sizes()[3];
    const int64_t sH = stride.empty() ? 1 : stride[0];
    const int64_t sW = stride.size() > 1 ? stride[1] : sH;
    const int64_t pH = padding.empty() ? 0 : padding[0];
    const int64_t pW = padding.size() > 1 ? padding[1] : pH;
    const int64_t dH = dilation.empty() ? 1 : dilation[0];
    const int64_t dW = dilation.size() > 1 ? dilation[1] : dH;
    if (sH <= 0 || sW <= 0 || dH <= 0 || dW <= 0) {
        return cpu_fallback::Kernel<"_conv_depthwise2d", sig::_conv_depthwise2d>::call(
            self, weight, kernel_size, bias, stride, padding, dilation);
    }
    const int64_t H_out = (H_in + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
    const int64_t W_out = (W_in + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
    const std::vector<int64_t> out_shape = {N, C, H_out, W_out};
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor filled_bias =
        has_bias ? bias.value()
                 : Tensor::zeros({C}, dtype, Device(DeviceType::PrivateUse1, index));
    AclArgs args;
    const AclTensorRef xr = args.tensor_format(self, ACL_FORMAT_NCHW);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCHW);
    const AclIntArrayRef kr = args.ints(kernel_size);
    const AclTensorRef br = args.tensor(filled_bias);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>{1, 1} : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>{0, 0} : padding);
    const AclIntArrayRef dilr = args.ints(dilation.empty() ? std::vector<int64_t>{1, 1} : dilation);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    api.run(index, xr, wr, kr, br, strr, padr, dilr, outr, 0);
    return out;
}

Tensor conv3d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || input.dtype() != weight.dtype() ||
        (bias.defined() && !bias.device().is_privateuse1()) ||
        input.dim() != 5 || weight.dim() != 5 ||
        has_negative_stride(input) || has_negative_stride(weight) ||
        !convolution_api().valid()) {
        return cpu_fallback::Kernel<"conv3d", sig::conv3d>::call(input, weight, bias, stride,
                                                                  padding, dilation, groups);
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const int64_t N = input.sizes()[0];
    const int64_t C_in = input.sizes()[1];
    const int64_t D_in = input.sizes()[2];
    const int64_t H_in = input.sizes()[3];
    const int64_t W_in = input.sizes()[4];
    const int64_t C_out = weight.sizes()[0];
    const int64_t kD = weight.sizes()[2];
    const int64_t kH = weight.sizes()[3];
    const int64_t kW = weight.sizes()[4];
    const int64_t sD = stride.empty() ? 1 : stride[0];
    const int64_t sH = stride.size() > 1 ? stride[1] : sD;
    const int64_t sW = stride.size() > 2 ? stride[2] : sH;
    const int64_t pD = padding.empty() ? 0 : padding[0];
    const int64_t pH = padding.size() > 1 ? padding[1] : pD;
    const int64_t pW = padding.size() > 2 ? padding[2] : pH;
    const int64_t dD = dilation.empty() ? 1 : dilation[0];
    const int64_t dH = dilation.size() > 1 ? dilation[1] : dD;
    const int64_t dW = dilation.size() > 2 ? dilation[2] : dH;
    const int64_t D_out = (D_in + 2 * pD - dD * (kD - 1) - 1) / sD + 1;
    const int64_t H_out = (H_in + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
    const int64_t W_out = (W_in + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
    const std::vector<int64_t> out_shape = {N, C_out, D_out, H_out, W_out};
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor b_aligned = align_conv_bias(bias, dtype);
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCDHW);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCDHW);
    const AclMaybeTensorRef br = args.maybe_tensor(b_aligned);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>{1, 1, 1} : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>{0, 0, 0} : padding);
    const AclIntArrayRef dilr = args.ints(dilation.empty() ? std::vector<int64_t>{1, 1, 1} : dilation);
    const AclIntArrayRef outpr = args.ints({0, 0, 0});
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCDHW);
    convolution_api().run(index, ir, wr, br, strr, padr, dilr, false, outpr, groups, outr,
                          conv_cube_math_type(dtype));
    return out;
}

// -- depthwise conv3d -------------------------------------------------------

// One filter per input channel is a grouped convolution with as many groups
// as channels; the volume operator already covers that split, so the depth
// extent needs no separate kernel.
Tensor conv_depthwise3d_kernel(const Tensor& self, const Tensor& weight,
                               const std::vector<int64_t>& kernel_size,
                               const std::optional<Tensor>& bias,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation) {
    (void)kernel_size;
    const Tensor b = bias.has_value() && bias->defined() ? *bias : Tensor();
    return conv3d_kernel(self, weight, b, stride, padding, dilation, self.size(-4));
}

// A one-dimensional convolution is the same operator on the axis a
// two-dimensional one calls the width: the operands are already three
// dimensional and their layout is the one the operator library names for that
// rank, so only the geometry differs from the plane case.
Tensor conv1d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, int64_t groups) {
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || input.dtype() != weight.dtype() ||
        (bias.defined() && !bias.device().is_privateuse1()) ||
        input.dim() != 3 || weight.dim() != 3 ||
        has_negative_stride(input) || has_negative_stride(weight) ||
        !convolution_api().valid()) {
        return cpu_fallback::Kernel<"conv1d", sig::conv1d>::call(input, weight, bias, stride,
                                                                  padding, dilation, groups);
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const int64_t N = input.sizes()[0];
    const int64_t C_out = weight.sizes()[0];
    const int64_t kL = weight.sizes()[2];
    const int64_t L_in = input.sizes()[2];
    const int64_t sL = stride.empty() ? 1 : stride[0];
    const int64_t pL = padding.empty() ? 0 : padding[0];
    const int64_t dL = dilation.empty() ? 1 : dilation[0];
    const int64_t L_out = (L_in + 2 * pL - dL * (kL - 1) - 1) / sL + 1;
    Tensor out = empty_on({N, C_out, L_out}, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor b_aligned = align_conv_bias(bias, dtype);
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCL);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCL);
    const AclMaybeTensorRef br = args.maybe_tensor(b_aligned);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>{1} : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>{0} : padding);
    const AclIntArrayRef dilr = args.ints(dilation.empty() ? std::vector<int64_t>{1} : dilation);
    const AclIntArrayRef outpr = args.ints({0});
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCL);
    convolution_api().run(index, ir, wr, br, strr, padr, dilr, false, outpr, groups, outr,
                          conv_cube_math_type(dtype));
    return out;
}

// -- convolution backward ----------------------------------------------------

const OpApi& convolution_backward_api() {
    static const OpApi api("aclnnConvolutionBackward");
    return api;
}

// The three gradients of a convolution share one backward launch: the mask
// names which of them the caller wants, and the rest are scratch.
bool conv_backward_operands(const Tensor& grad_output, const Tensor& input,
                            const Tensor& weight, int64_t groups) {
    return grad_output.device().is_privateuse1() && input.device().is_privateuse1() &&
           weight.device().is_privateuse1() && is_native_float(input.dtype()) &&
           grad_output.dtype() == input.dtype() && weight.dtype() == input.dtype() &&
           input.dim() >= 3 && input.dim() <= 5 && grad_output.dim() == input.dim() &&
           weight.dim() == input.dim() && groups > 0 && !has_negative_stride(grad_output) &&
           !has_negative_stride(input) && !has_negative_stride(weight) &&
           convolution_backward_api().valid();
}

// ``bias_sizes`` is the forward bias shape; an empty list stands for the
// channel count of the output, which the bias gradient always has.
std::tuple<Tensor, Tensor, Tensor> conv_backward_launch(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& bias_sizes, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups, const std::vector<bool>& mask) {
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const bool want_dx = mask.size() > 0 && mask[0];
    const bool want_dw = mask.size() > 1 && mask[1];
    const bool want_db = mask.size() > 2 && mask[2];
    Tensor grad_input = want_dx ? empty_on(input.sizes().vec(), dtype, index) : Tensor();
    Tensor grad_weight = want_dw ? empty_on(weight.sizes().vec(), dtype, index) : Tensor();
    const std::vector<int64_t> bias_shape =
        bias_sizes.empty() ? std::vector<int64_t>{grad_output.sizes()[1]} : bias_sizes;
    Tensor grad_bias = want_db ? empty_on(bias_shape, dtype, index) : Tensor();
    const aclFormat format = input.dim() == 3 ? ACL_FORMAT_NCL
                             : input.dim() == 4 ? ACL_FORMAT_NCHW
                                                : ACL_FORMAT_NCDHW;
    AclArgs args;
    const AclTensorRef gr = args.tensor_format(grad_output, format);
    const AclTensorRef ir = args.tensor_format(input, format);
    const AclTensorRef wr = args.tensor_format(weight, format);
    const AclIntArrayRef bsr = args.ints(bias_shape);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>(input.dim() - 2, 1) : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>(input.dim() - 2, 0) : padding);
    const AclIntArrayRef dilr = args.ints(dilation.empty() ? std::vector<int64_t>(input.dim() - 2, 1) : dilation);
    const AclIntArrayRef opr = args.ints(output_padding.empty()
                                             ? std::vector<int64_t>(input.dim() - 2, 0)
                                             : output_padding);
    const AclBoolArrayRef maskr = args.bools(mask);
    const AclTensorRef dxr = want_dx ? args.tensor_format(grad_input, format) : AclTensorRef{};
    const AclTensorRef dwr = want_dw ? args.tensor_format(grad_weight, format) : AclTensorRef{};
    const AclTensorRef dbr = want_db ? args.tensor(grad_bias) : AclTensorRef{};
    convolution_backward_api().run(index, gr, ir, wr, bsr, strr, padr, dilr, transposed, opr,
                                   static_cast<int>(groups), maskr, conv_cube_math_type(dtype),
                                   dxr, dwr, dbr);
    return {grad_input, grad_weight, grad_bias};
}

// Autograd invokes conv2d_grad_input immediately followed by conv2d_grad_weight
// with identical operands. Coalescing both into a single aclnnConvolutionBackward
// ({true, true, false}) halves backward kernel setup and launch overhead.
struct CoalescedConv2dDwCache {
    bool valid = false;
    const void* go_ptr = nullptr;
    const void* in_ptr = nullptr;
    const void* w_ptr = nullptr;
    std::vector<int64_t> go_shape;
    std::vector<int64_t> in_shape;
    std::vector<int64_t> w_shape;
    std::vector<int64_t> stride;
    std::vector<int64_t> padding;
    std::vector<int64_t> dilation;
    int64_t groups = 0;
    DType dtype = DType::Float32;
    Tensor grad_weight;

    void clear() {
        valid = false;
        grad_weight = Tensor();
    }
};

thread_local CoalescedConv2dDwCache t_conv2d_dw_cache;

Tensor conv2d_grad_input_kernel(const Tensor& grad_output, const Tensor& input,
                                const Tensor& weight, const std::vector<int64_t>& stride,
                                const std::vector<int64_t>& padding,
                                const std::vector<int64_t>& dilation, int64_t groups) {
    t_conv2d_dw_cache.clear();
    if (!conv_backward_operands(grad_output, input, weight, groups)) {
        return cpu_fallback::Kernel<"conv2d_grad_input", sig::conv2d_grad_input>::call(
            grad_output, input, weight, stride, padding, dilation, groups);
    }
    auto [dx, dw, _db] = conv_backward_launch(
        grad_output, input, weight, {}, stride, padding, dilation, false, {},
        groups, {true, true, false});
    (void)_db;
    t_conv2d_dw_cache.valid = true;
    t_conv2d_dw_cache.go_ptr = grad_output.data_ptr();
    t_conv2d_dw_cache.in_ptr = input.data_ptr();
    t_conv2d_dw_cache.w_ptr = weight.data_ptr();
    t_conv2d_dw_cache.go_shape = grad_output.sizes().vec();
    t_conv2d_dw_cache.in_shape = input.sizes().vec();
    t_conv2d_dw_cache.w_shape = weight.sizes().vec();
    t_conv2d_dw_cache.stride = stride;
    t_conv2d_dw_cache.padding = padding;
    t_conv2d_dw_cache.dilation = dilation;
    t_conv2d_dw_cache.groups = groups;
    t_conv2d_dw_cache.dtype = input.dtype();
    t_conv2d_dw_cache.grad_weight = std::move(dw);
    return dx;
}

Tensor conv2d_grad_weight_kernel(const Tensor& grad_output, const Tensor& input,
                                 const Tensor& weight, const std::vector<int64_t>& stride,
                                 const std::vector<int64_t>& padding,
                                 const std::vector<int64_t>& dilation, int64_t groups) {
    if (t_conv2d_dw_cache.valid &&
        t_conv2d_dw_cache.go_ptr == grad_output.data_ptr() &&
        t_conv2d_dw_cache.in_ptr == input.data_ptr() &&
        t_conv2d_dw_cache.w_ptr == weight.data_ptr() &&
        t_conv2d_dw_cache.groups == groups &&
        t_conv2d_dw_cache.dtype == input.dtype() &&
        t_conv2d_dw_cache.go_shape == grad_output.sizes().vec() &&
        t_conv2d_dw_cache.in_shape == input.sizes().vec() &&
        t_conv2d_dw_cache.w_shape == weight.sizes().vec() &&
        t_conv2d_dw_cache.stride == stride &&
        t_conv2d_dw_cache.padding == padding &&
        t_conv2d_dw_cache.dilation == dilation) {
        Tensor dw = std::move(t_conv2d_dw_cache.grad_weight);
        t_conv2d_dw_cache.clear();
        return dw;
    }
    t_conv2d_dw_cache.clear();
    if (!conv_backward_operands(grad_output, input, weight, groups)) {
        return cpu_fallback::Kernel<"conv2d_grad_weight", sig::conv2d_grad_weight>::call(
            grad_output, input, weight, stride, padding, dilation, groups);
    }
    return std::get<1>(conv_backward_launch(
        grad_output, input, weight, {}, stride, padding, dilation, false, {},
        groups, {false, true, false}));
}

#define TP_NPU_CONV_GRAD(NAME, WANT)                                              \
    Tensor NAME##_kernel(const Tensor& grad_output, const Tensor& input,           \
                         const Tensor& weight, const std::vector<int64_t>& stride, \
                         const std::vector<int64_t>& padding,                      \
                         const std::vector<int64_t>& dilation, int64_t groups) {    \
        if constexpr (WANT == 2) {                                                 \
            if (grad_output.device().is_privateuse1() &&                           \
                is_native_float(grad_output.dtype()) && grad_output.dim() >= 3) {  \
                return conv_grad_bias_fast(grad_output);                           \
            }                                                                      \
        }                                                                          \
        if (!conv_backward_operands(grad_output, input, weight, groups)) {         \
            return cpu_fallback::Kernel<#NAME, sig::NAME>::call(                   \
                grad_output, input, weight, stride, padding, dilation, groups);     \
        }                                                                          \
        return std::get<WANT>(conv_backward_launch(                                 \
            grad_output, input, weight, {}, stride, padding, dilation, false, {},   \
            groups, {WANT == 0, WANT == 1, WANT == 2}));                           \
    }

TP_NPU_CONV_GRAD(conv1d_grad_input, 0)
TP_NPU_CONV_GRAD(conv1d_grad_weight, 1)
TP_NPU_CONV_GRAD(conv1d_grad_bias, 2)
TP_NPU_CONV_GRAD(conv2d_grad_bias, 2)
TP_NPU_CONV_GRAD(conv3d_grad_input, 0)
TP_NPU_CONV_GRAD(conv3d_grad_weight, 1)
TP_NPU_CONV_GRAD(conv3d_grad_bias, 2)
#undef TP_NPU_CONV_GRAD

// The transposed convolution walks the operands in the other direction, so its
// gradients reuse the same backward launch with the transposed flag set.  As
// before, the mask names which of the three gradients the caller wants and the
// rest are scratch.
#define TP_NPU_CONV_TRANSPOSE_GRAD(NAME, WANT)                                    \
    Tensor NAME##_kernel(const Tensor& grad_output, const Tensor& input,           \
                         const Tensor& weight, const std::vector<int64_t>& stride, \
                         const std::vector<int64_t>& padding,                      \
                         const std::vector<int64_t>& output_padding, int64_t groups, \
                         const std::vector<int64_t>& dilation) {                   \
        if constexpr (WANT == 2) {                                                 \
            if (grad_output.device().is_privateuse1() &&                           \
                is_native_float(grad_output.dtype()) && grad_output.dim() >= 3) {  \
                return conv_grad_bias_fast(grad_output);                           \
            }                                                                      \
        }                                                                          \
        if (!conv_backward_operands(grad_output, input, weight, groups)) {         \
            return cpu_fallback::Kernel<#NAME, sig::NAME>::call(                   \
                grad_output, input, weight, stride, padding, output_padding, groups, \
                dilation);                                                         \
        }                                                                          \
        return std::get<WANT>(conv_backward_launch(                                 \
            grad_output, input, weight, {}, stride, padding, dilation, true,        \
            output_padding, groups, {WANT == 0, WANT == 1, WANT == 2}));            \
    }

TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose1d_grad_input, 0)
TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose1d_grad_weight, 1)
TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose1d_grad_bias, 2)
TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose2d_grad_input, 0)
TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose2d_grad_weight, 1)
TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose2d_grad_bias, 2)
TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose3d_grad_input, 0)
TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose3d_grad_weight, 1)
TP_NPU_CONV_TRANSPOSE_GRAD(conv_transpose3d_grad_bias, 2)
#undef TP_NPU_CONV_TRANSPOSE_GRAD

std::tuple<Tensor, Tensor, Tensor> convolution_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::optional<std::vector<int64_t>>& bias_sizes, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups,
    const std::vector<bool>& output_mask) {
    if (!conv_backward_operands(grad_output, input, weight, groups)) {
        return cpu_fallback::Kernel<"convolution_backward", sig::convolution_backward>::call(
            grad_output, input, weight, bias_sizes, stride, padding, dilation, transposed,
            output_padding, groups, output_mask);
    }
    const std::vector<int64_t> bias_shape =
        bias_sizes.has_value() ? bias_sizes.value() : std::vector<int64_t>{};
    return conv_backward_launch(grad_output, input, weight, bias_shape, stride, padding,
                                dilation, transposed, output_padding, groups, output_mask);
}

// The extension point for backends registered outside this tree answers the
// same routing as the convolution backward pass; the bias shape comes from
// the caller's mask rather than a separate argument.
std::tuple<Tensor, Tensor, Tensor> convolution_backward_overrideable_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& weight,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups,
    const std::vector<bool>& output_mask) {
    return convolution_backward_kernel(grad_output, input, weight, std::nullopt, stride, padding,
                                       dilation, transposed, output_padding, groups, output_mask);
}

// A transposed convolution walks the same operands in the other direction:
// every input position spreads over the kernel and the stride decides how far
// apart the results land.  The output length follows from that geometry and
// the extra entries the caller asks for at the far edge.
Tensor conv_transpose1d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || input.dtype() != weight.dtype() ||
        (bias.defined() && !bias.device().is_privateuse1()) ||
        input.dim() != 3 || weight.dim() != 3 ||
        has_negative_stride(input) || has_negative_stride(weight) ||
        !convolution_api().valid()) {
        return cpu_fallback::Kernel<"conv_transpose1d", sig::conv_transpose1d>::call(
            input, weight, bias, stride, padding, output_padding, groups, dilation);
    }
    const int index = index_of(input.device());
    const int64_t N = input.sizes()[0];
    // A transposed convolution stores the channels in the other order: the
    // weight is [in_channels, out_channels / groups, ...].
    const int64_t C_out = weight.sizes()[1] * groups;
    const int64_t kL = weight.sizes()[2];
    const int64_t L_in = input.sizes()[2];
    const int64_t sL = stride.empty() ? 1 : stride[0];
    const int64_t pL = padding.empty() ? 0 : padding[0];
    const int64_t oL = output_padding.empty() ? 0 : output_padding[0];
    const int64_t dL = dilation.empty() ? 1 : dilation[0];
    const int64_t L_out = (L_in - 1) * sL - 2 * pL + dL * (kL - 1) + 1 + oL;
    Tensor out = empty_on({N, C_out, L_out}, input.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor b_aligned = align_conv_bias(bias, input.dtype());
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCL);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCL);
    const AclMaybeTensorRef br = args.maybe_tensor(b_aligned);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>{1} : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>{0} : padding);
    const AclIntArrayRef dilr = args.ints(dilation.empty() ? std::vector<int64_t>{1} : dilation);
    const AclIntArrayRef outpr = args.ints(output_padding.empty() ? std::vector<int64_t>{0}
                                                                  : output_padding);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCL);
    convolution_api().run(index, ir, wr, br, strr, padr, dilr, true, outpr, groups, outr,
                          conv_cube_math_type(input.dtype()));
    return out;
}

Tensor conv_transpose2d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || input.dtype() != weight.dtype() ||
        (bias.defined() && !bias.device().is_privateuse1()) ||
        input.dim() != 4 || weight.dim() != 4 ||
        has_negative_stride(input) || has_negative_stride(weight) ||
        !convolution_api().valid()) {
        return cpu_fallback::Kernel<"conv_transpose2d", sig::conv_transpose2d>::call(
            input, weight, bias, stride, padding, output_padding, groups, dilation);
    }
    const int index = index_of(input.device());
    const int64_t N = input.sizes()[0];
    const int64_t C_out = weight.sizes()[1] * groups;
    const int64_t kH = weight.sizes()[2];
    const int64_t kW = weight.sizes()[3];
    const int64_t H_in = input.sizes()[2];
    const int64_t W_in = input.sizes()[3];
    const int64_t sH = stride.empty() ? 1 : stride[0];
    const int64_t sW = stride.size() > 1 ? stride[1] : sH;
    const int64_t pH = padding.empty() ? 0 : padding[0];
    const int64_t pW = padding.size() > 1 ? padding[1] : pH;
    const int64_t oH = output_padding.empty() ? 0 : output_padding[0];
    const int64_t oW = output_padding.size() > 1 ? output_padding[1] : oH;
    const int64_t dH = dilation.empty() ? 1 : dilation[0];
    const int64_t dW = dilation.size() > 1 ? dilation[1] : dH;
    const int64_t H_out = (H_in - 1) * sH - 2 * pH + dH * (kH - 1) + 1 + oH;
    const int64_t W_out = (W_in - 1) * sW - 2 * pW + dW * (kW - 1) + 1 + oW;
    Tensor out = empty_on({N, C_out, H_out, W_out}, input.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor b_aligned = align_conv_bias(bias, input.dtype());
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCHW);
    const AclMaybeTensorRef br = args.maybe_tensor(b_aligned);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>{1, 1} : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>{0, 0} : padding);
    const AclIntArrayRef dilr = args.ints(dilation.empty() ? std::vector<int64_t>{1, 1} : dilation);
    const AclIntArrayRef outpr = args.ints(output_padding.empty() ? std::vector<int64_t>{0, 0}
                                                                  : output_padding);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    convolution_api().run(index, ir, wr, br, strr, padr, dilr, true, outpr, groups, outr,
                          conv_cube_math_type(input.dtype()));
    return out;
}

Tensor conv_transpose3d_kernel(const Tensor& input, const Tensor& weight, const Tensor& bias,
                               const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& output_padding, int64_t groups,
                               const std::vector<int64_t>& dilation) {
    if (!input.device().is_privateuse1() || !weight.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || input.dtype() != weight.dtype() ||
        (bias.defined() && !bias.device().is_privateuse1()) ||
        input.dim() != 5 || weight.dim() != 5 ||
        has_negative_stride(input) || has_negative_stride(weight) ||
        !convolution_api().valid()) {
        return cpu_fallback::Kernel<"conv_transpose3d", sig::conv_transpose3d>::call(
            input, weight, bias, stride, padding, output_padding, groups, dilation);
    }
    const int index = index_of(input.device());
    const int64_t N = input.sizes()[0];
    const int64_t C_out = weight.sizes()[1] * groups;
    const int64_t kD = weight.sizes()[2];
    const int64_t kH = weight.sizes()[3];
    const int64_t kW = weight.sizes()[4];
    const int64_t D_in = input.sizes()[2];
    const int64_t H_in = input.sizes()[3];
    const int64_t W_in = input.sizes()[4];
    const int64_t sD = stride.empty() ? 1 : stride[0];
    const int64_t sH = stride.size() > 1 ? stride[1] : sD;
    const int64_t sW = stride.size() > 2 ? stride[2] : sH;
    const int64_t pD = padding.empty() ? 0 : padding[0];
    const int64_t pH = padding.size() > 1 ? padding[1] : pD;
    const int64_t pW = padding.size() > 2 ? padding[2] : pH;
    const int64_t oD = output_padding.empty() ? 0 : output_padding[0];
    const int64_t oH = output_padding.size() > 1 ? output_padding[1] : oD;
    const int64_t oW = output_padding.size() > 2 ? output_padding[2] : oH;
    const int64_t dD = dilation.empty() ? 1 : dilation[0];
    const int64_t dH = dilation.size() > 1 ? dilation[1] : dD;
    const int64_t dW = dilation.size() > 2 ? dilation[2] : dH;
    const int64_t D_out = (D_in - 1) * sD - 2 * pD + dD * (kD - 1) + 1 + oD;
    const int64_t H_out = (H_in - 1) * sH - 2 * pH + dH * (kH - 1) + 1 + oH;
    const int64_t W_out = (W_in - 1) * sW - 2 * pW + dW * (kW - 1) + 1 + oW;
    Tensor out = empty_on({N, C_out, D_out, H_out, W_out}, input.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor b_aligned = align_conv_bias(bias, input.dtype());
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCDHW);
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_NCDHW);
    const AclMaybeTensorRef br = args.maybe_tensor(b_aligned);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>{1, 1, 1} : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>{0, 0, 0} : padding);
    const AclIntArrayRef dilr = args.ints(dilation.empty() ? std::vector<int64_t>{1, 1, 1} : dilation);
    const AclIntArrayRef outpr = args.ints(output_padding.empty()
                                               ? std::vector<int64_t>{0, 0, 0}
                                               : output_padding);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCDHW);
    convolution_api().run(index, ir, wr, br, strr, padr, dilr, true, outpr, groups, outr,
                          conv_cube_math_type(input.dtype()));
    return out;
}

// The rank-agnostic entry: it names no axis layout of its own, so the rank of
// the operands selects the spelling that does.  A transposed convolution is a
// different operator and stays where it is.
Tensor convolution_kernel(const Tensor& input, const Tensor& weight,
                          const std::optional<Tensor>& bias,
                          const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                          const std::vector<int64_t>& dilation, bool transposed,
                          const std::vector<int64_t>& output_padding, int64_t groups) {
    const bool has_bias = bias.has_value() && bias->defined();
    if (input.dim() < 3 || input.dim() > 5 || input.dim() != weight.dim() ||
        !input.device().is_privateuse1() || !weight.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || input.dtype() != weight.dtype() ||
        (has_bias && !bias->device().is_privateuse1()) ||
        has_negative_stride(input) || has_negative_stride(weight) ||
        !convolution_api().valid()) {
        return cpu_fallback::Kernel<"convolution", sig::convolution>::call(
            input, weight, bias, stride, padding, dilation, transposed, output_padding, groups);
    }
    const Tensor b = has_bias ? *bias : Tensor();
    if (transposed) {
        if (input.dim() == 3) {
            return conv_transpose1d_kernel(input, weight, b, stride, padding, output_padding,
                                           groups, dilation);
        }
        if (input.dim() == 4) {
            return conv_transpose2d_kernel(input, weight, b, stride, padding, output_padding,
                                           groups, dilation);
        }
        return conv_transpose3d_kernel(input, weight, b, stride, padding, output_padding,
                                       groups, dilation);
    }
    if (input.dim() == 3) {
        return conv1d_kernel(input, weight, b, stride, padding, dilation, groups);
    }
    if (input.dim() == 4) {
        return conv2d_kernel(input, weight, b, stride, padding, dilation, groups);
    }
    return conv3d_kernel(input, weight, b, stride, padding, dilation, groups);
}

// The backend-override spelling of the rank-agnostic entry: it carries no
// layout of its own either, so the same launch serves it.
Tensor convolution_overrideable_kernel(
    const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool transposed,
    const std::vector<int64_t>& output_padding, int64_t groups) {
    return convolution_kernel(input, weight, bias, stride, padding, dilation, transposed,
                              output_padding, groups);
}

// -- max_pool2d -------------------------------------------------------------

const OpApi& max_pool2d_api() {
    static const OpApi api("aclnnMaxPool2dWithIndices");
    return api;
}

// The geometry of a 2-d pooling window: the output size the input, kernel,
// stride, padding and dilation imply, and those parameters with their
// defaults filled in.
struct PoolGeometry {
    int64_t N = 0, C = 0, H_in = 0, W_in = 0;
    int64_t kH = 0, kW = 0, sH = 0, sW = 0, pH = 0, pW = 0, dH = 0, dW = 0;
    int64_t H_out = 0, W_out = 0;
};

bool pool_geometry(const Tensor& input, const std::vector<int64_t>& kernel_size,
                   const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                   const std::vector<int64_t>& dilation, bool ceil_mode, PoolGeometry* g) {
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dim() != 4 || has_negative_stride(input)) {
        return false;
    }
    g->N = input.sizes()[0];
    g->C = input.sizes()[1];
    g->H_in = input.sizes()[2];
    g->W_in = input.sizes()[3];
    g->kH = kernel_size.empty() ? g->H_in : kernel_size[0];
    g->kW = kernel_size.size() > 1 ? kernel_size[1] : g->kH;
    g->sH = stride.empty() ? g->kH : stride[0];
    g->sW = stride.size() > 1 ? stride[1] : g->sH;
    g->pH = padding.empty() ? 0 : padding[0];
    g->pW = padding.size() > 1 ? padding[1] : g->pH;
    g->dH = dilation.empty() ? 1 : dilation[0];
    g->dW = dilation.size() > 1 ? dilation[1] : g->dH;
    if (ceil_mode) {
        g->H_out =
            static_cast<int64_t>(std::ceil(static_cast<double>(g->H_in + 2 * g->pH -
                                                               g->dH * (g->kH - 1)) /
                                           g->sH)) +
            1;
        g->W_out =
            static_cast<int64_t>(std::ceil(static_cast<double>(g->W_in + 2 * g->pW -
                                                               g->dW * (g->kW - 1)) /
                                           g->sW)) +
            1;
    } else {
        g->H_out = (g->H_in + 2 * g->pH - g->dH * (g->kH - 1) - 1) / g->sH + 1;
        g->W_out = (g->W_in + 2 * g->pW - g->dW * (g->kW - 1) - 1) / g->sW + 1;
    }
    if (g->H_out < 1) g->H_out = 1;
    if (g->W_out < 1) g->W_out = 1;
    return true;
}

// Both max-pool forms go through ``aclnnMaxPool2dWithIndices``: the fused
// ``max_pool2d`` simply drops the window indices the operator also produces.
std::tuple<Tensor, Tensor> max_pool2d_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    PoolGeometry g;
    if (!pool_geometry(input, kernel_size, stride, padding, dilation, ceil_mode, &g) ||
        !max_pool2d_api().valid()) {
        return cpu_fallback::Kernel<"max_pool2d_with_indices",
                                    sig::max_pool2d_with_indices>::call(
            input, kernel_size, stride, padding, dilation, ceil_mode);
    }
    const int index = index_of(input.device());
    const std::vector<int64_t> out_shape = {g.N, g.C, g.H_out, g.W_out};
    Tensor out = empty_on(out_shape, input.dtype(), index);
    // aclnnMaxPool2dWithIndices: indices are int32, same shape as the output.
    Tensor idx = empty_on(out_shape, DType::Int32, index);
    if (out.numel() == 0) return {out, cast_on_device(idx, DType::Int64)};
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_ND);
    const AclIntArrayRef kr = args.ints({g.kH, g.kW});
    const AclIntArrayRef strr = args.ints({g.sH, g.sW});
    const AclIntArrayRef padr = args.ints({g.pH, g.pW});
    const AclIntArrayRef dilr = args.ints({g.dH, g.dW});
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_ND);
    const AclTensorRef idxr = args.tensor_format(idx, ACL_FORMAT_ND);
    max_pool2d_api().run(index, ir, kr, strr, padr, dilr, ceil_mode, outr, idxr);
    return {out, cast_on_device(idx, DType::Int64)};
}

// Cache the Int32 indices computed during max_pool2d forward so the matching
// max_pool2d_backward avoids both re-running forward and Int32->Int64->Int32 casts.
struct MaxPool2dIdxCache {
    bool valid = false;
    const void* in_ptr = nullptr;
    std::vector<int64_t> in_shape;
    int64_t kH = 0, kW = 0, sH = 0, sW = 0, pH = 0, pW = 0, dH = 0, dW = 0;
    bool ceil_mode = false;
    DType dtype = DType::Float32;
    Tensor idx_i32;

    void clear() {
        valid = false;
        idx_i32 = Tensor();
    }
};

thread_local MaxPool2dIdxCache t_maxpool2d_idx_cache;

Tensor max_pool2d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         const std::vector<int64_t>& dilation, bool ceil_mode) {
    PoolGeometry g;
    if (!pool_geometry(input, kernel_size, stride, padding, dilation, ceil_mode, &g) ||
        !max_pool2d_api().valid()) {
        return cpu_fallback::Kernel<"max_pool2d", sig::max_pool2d>::call(
            input, kernel_size, stride, padding, dilation, ceil_mode);
    }
    const int index = index_of(input.device());
    const std::vector<int64_t> out_shape = {g.N, g.C, g.H_out, g.W_out};
    Tensor out = empty_on(out_shape, input.dtype(), index);
    Tensor idx = empty_on(out_shape, DType::Int32, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_ND);
    const AclIntArrayRef kr = args.ints({g.kH, g.kW});
    const AclIntArrayRef strr = args.ints({g.sH, g.sW});
    const AclIntArrayRef padr = args.ints({g.pH, g.pW});
    const AclIntArrayRef dilr = args.ints({g.dH, g.dW});
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_ND);
    const AclTensorRef idxr = args.tensor_format(idx, ACL_FORMAT_ND);
    max_pool2d_api().run(index, ir, kr, strr, padr, dilr, ceil_mode, outr, idxr);
    t_maxpool2d_idx_cache.valid = true;
    t_maxpool2d_idx_cache.in_ptr = input.data_ptr();
    t_maxpool2d_idx_cache.in_shape = input.sizes().vec();
    t_maxpool2d_idx_cache.kH = g.kH; t_maxpool2d_idx_cache.kW = g.kW;
    t_maxpool2d_idx_cache.sH = g.sH; t_maxpool2d_idx_cache.sW = g.sW;
    t_maxpool2d_idx_cache.pH = g.pH; t_maxpool2d_idx_cache.pW = g.pW;
    t_maxpool2d_idx_cache.dH = g.dH; t_maxpool2d_idx_cache.dW = g.dW;
    t_maxpool2d_idx_cache.ceil_mode = ceil_mode;
    t_maxpool2d_idx_cache.dtype = input.dtype();
    t_maxpool2d_idx_cache.idx_i32 = std::move(idx);
    return out;
}

Tensor max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode,
    const std::optional<Tensor>& indices);

Tensor max_pool2d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation, bool ceil_mode) {
    static const OpApi api("aclnnMaxPool2dWithIndicesBackward");
    PoolGeometry g;
    if (!pool_geometry(input, kernel_size, stride, padding, dilation, ceil_mode, &g) ||
        !api.valid() || grad_output.dtype() != input.dtype() ||
        grad_output.sizes().vec() != std::vector<int64_t>({g.N, g.C, g.H_out, g.W_out})) {
        return cpu_fallback::Kernel<"max_pool2d_backward", sig::max_pool2d_backward>::call(
            grad_output, input, kernel_size, stride, padding, dilation, ceil_mode);
    }
    Tensor idx_i32;
    if (t_maxpool2d_idx_cache.valid &&
        t_maxpool2d_idx_cache.in_ptr == input.data_ptr() &&
        t_maxpool2d_idx_cache.dtype == input.dtype() &&
        t_maxpool2d_idx_cache.kH == g.kH && t_maxpool2d_idx_cache.kW == g.kW &&
        t_maxpool2d_idx_cache.sH == g.sH && t_maxpool2d_idx_cache.sW == g.sW &&
        t_maxpool2d_idx_cache.pH == g.pH && t_maxpool2d_idx_cache.pW == g.pW &&
        t_maxpool2d_idx_cache.dH == g.dH && t_maxpool2d_idx_cache.dW == g.dW &&
        t_maxpool2d_idx_cache.ceil_mode == ceil_mode &&
        t_maxpool2d_idx_cache.in_shape == input.sizes().vec()) {
        idx_i32 = std::move(t_maxpool2d_idx_cache.idx_i32);
        t_maxpool2d_idx_cache.clear();
    } else {
        t_maxpool2d_idx_cache.clear();
        const int index = index_of(input.device());
        const std::vector<int64_t> out_shape = {g.N, g.C, g.H_out, g.W_out};
        Tensor tmp_out = empty_on(out_shape, input.dtype(), index);
        idx_i32 = empty_on(out_shape, DType::Int32, index);
        AclArgs args;
        const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_ND);
        const AclIntArrayRef kr = args.ints({g.kH, g.kW});
        const AclIntArrayRef strr = args.ints({g.sH, g.sW});
        const AclIntArrayRef padr = args.ints({g.pH, g.pW});
        const AclIntArrayRef dilr = args.ints({g.dH, g.dW});
        const AclTensorRef outr = args.tensor_format(tmp_out, ACL_FORMAT_ND);
        const AclTensorRef idxr = args.tensor_format(idx_i32, ACL_FORMAT_ND);
        max_pool2d_api().run(index, ir, kr, strr, padr, dilr, ceil_mode, outr, idxr);
    }
    return max_pool2d_with_indices_backward_kernel(
        grad_output, input, kernel_size, stride, padding, dilation, ceil_mode,
        std::make_optional(idx_i32));
}

Tensor max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode,
    const std::optional<Tensor>& indices) {
    static const OpApi api("aclnnMaxPool2dWithIndicesBackward");
    PoolGeometry g;
    const bool have_indices = indices.has_value() && indices->device().is_privateuse1();
    if (!pool_geometry(input, kernel_size, stride, padding, dilation, ceil_mode, &g) ||
        !api.valid() || !have_indices || grad_output.dtype() != input.dtype() ||
        grad_output.sizes().vec() != std::vector<int64_t>({g.N, g.C, g.H_out, g.W_out}) ||
        indices->sizes().vec() != grad_output.sizes().vec()) {
        return cpu_fallback::Kernel<"max_pool2d_with_indices_backward",
                                    sig::max_pool2d_with_indices_backward>::call(
            grad_output, input, kernel_size, stride, padding, dilation, ceil_mode, indices);
    }
    const int index = index_of(input.device());
    // CANN 9.2 aclnnMaxPool2dWithIndicesBackward supports Float32 only; upcast
    // BF16/FP16 on-device and cast grad_input back so AMP runs with zero fallbacks.
    const DType orig_dtype = input.dtype();
    const DType work_dtype = DType::Float32;
    const Tensor dy = compute_operand(grad_output, work_dtype);
    const Tensor x = compute_operand(input, work_dtype);
    // The forward published int64 indices; the operator wants int32.
    const Tensor idx = indices->dtype() == DType::Int32
                           ? *indices
                           : cast_on_device(*indices, DType::Int32);
    Tensor dx = empty_on(input.sizes().vec(), work_dtype, index);
    if (dx.numel() == 0) {
        return orig_dtype == work_dtype ? dx : empty_on(input.sizes().vec(), orig_dtype, index);
    }
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_ND);
    const AclTensorRef xr = args.tensor_format(x, ACL_FORMAT_ND);
    const AclTensorRef idxr = args.tensor_format(idx, ACL_FORMAT_ND);
    const AclIntArrayRef kr = args.ints({g.kH, g.kW});
    const AclIntArrayRef strr = args.ints({g.sH, g.sW});
    const AclIntArrayRef padr = args.ints({g.pH, g.pW});
    const AclIntArrayRef dilr = args.ints({g.dH, g.dW});
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_ND);
    api.run(index, dyr, xr, idxr, kr, strr, padr, dilr, ceil_mode, dxr);
    return orig_dtype == work_dtype ? dx : cast_on_device(dx, orig_dtype);
}

// -- avg_pool2d -------------------------------------------------------------

const OpApi& avg_pool2d_api() {
    static const OpApi api("aclnnAvgPool2d");
    return api;
}

Tensor avg_pool2d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         bool ceil_mode, bool count_include_pad,
                         ::std::optional<int64_t> divisor_override) {
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dim() != 4 || has_negative_stride(input) ||
        !avg_pool2d_api().valid()) {
        return cpu_fallback::Kernel<"avg_pool2d", sig::avg_pool2d>::call(
            input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const int64_t N = input.sizes()[0];
    const int64_t C = input.sizes()[1];
    const int64_t H_in = input.sizes()[2];
    const int64_t W_in = input.sizes()[3];
    const int64_t kH = kernel_size.empty() ? H_in : kernel_size[0];
    const int64_t kW = kernel_size.size() > 1 ? kernel_size[1] : kH;
    const int64_t sH = stride.empty() ? kH : stride[0];
    const int64_t sW = stride.size() > 1 ? stride[1] : sH;
    const int64_t pH = padding.empty() ? 0 : padding[0];
    const int64_t pW = padding.size() > 1 ? padding[1] : pH;
    int64_t H_out, W_out;
    if (ceil_mode) {
        H_out = static_cast<int64_t>(std::ceil(static_cast<double>(H_in + 2 * pH - (kH - 1)) / sH)) + 1;
        W_out = static_cast<int64_t>(std::ceil(static_cast<double>(W_in + 2 * pW - (kW - 1)) / sW)) + 1;
    } else {
        H_out = (H_in + 2 * pH - (kH - 1) - 1) / sH + 1;
        W_out = (W_in + 2 * pW - (kW - 1) - 1) / sW + 1;
    }
    if (H_out < 1) H_out = 1;
    if (W_out < 1) W_out = 1;
    const std::vector<int64_t> out_shape = {N, C, H_out, W_out};
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclIntArrayRef kr = args.ints({kH, kW});
    const AclIntArrayRef strr = args.ints({sH, sW});
    const AclIntArrayRef padr = args.ints({pH, pW});
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    avg_pool2d_api().run(index, ir, kr, strr, padr, ceil_mode, count_include_pad,
                         divisor_override.value_or(0), 0, outr);
    return out;
}

Tensor avg_pool2d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding, bool ceil_mode,
                                  bool count_include_pad,
                                  ::std::optional<int64_t> divisor_override) {
    static const OpApi api("aclnnAvgPool2dBackward");
    PoolGeometry g;
    if (!pool_geometry(input, kernel_size, stride, padding, {}, ceil_mode, &g) || !api.valid() ||
        grad_output.dtype() != input.dtype() ||
        grad_output.sizes().vec() != std::vector<int64_t>({g.N, g.C, g.H_out, g.W_out})) {
        return cpu_fallback::Kernel<"avg_pool2d_backward", sig::avg_pool2d_backward>::call(
            grad_output, input, kernel_size, stride, padding, ceil_mode, count_include_pad,
            divisor_override);
    }
    const int index = index_of(input.device());
    const Tensor dy = compute_operand(grad_output, input.dtype());
    const Tensor x = compute_operand(input, input.dtype());
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCHW);
    const AclTensorRef xr = args.tensor_format(x, ACL_FORMAT_NCHW);
    const AclIntArrayRef kr = args.ints({g.kH, g.kW});
    const AclIntArrayRef strr = args.ints({g.sH, g.sW});
    const AclIntArrayRef padr = args.ints({g.pH, g.pW});
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCHW);
    api.run(index, dyr, xr, kr, strr, padr, ceil_mode, count_include_pad,
            divisor_override.value_or(0), 0, dxr);
    return dx;
}

// -- pooling in three dimensions --------------------------------------------

// The geometry of a 3-d pooling window: the output size the input, kernel,
// stride, padding and dilation imply, and those parameters with their
// defaults filled in.
struct PoolGeometry3D {
    int64_t N = 0, C = 0, D_in = 0, H_in = 0, W_in = 0;
    int64_t kD = 0, kH = 0, kW = 0;
    int64_t sD = 0, sH = 0, sW = 0;
    int64_t pD = 0, pH = 0, pW = 0;
    int64_t dD = 0, dH = 0, dW = 0;
    int64_t D_out = 0, H_out = 0, W_out = 0;
};

// One component of the windowed extent.  A padded extent divides away evenly
// under floor rounding; the ceiling form keeps the tail window when the
// window reaches into it.
int64_t pool_extent(int64_t in, int64_t k, int64_t s, int64_t p, int64_t d, bool ceil_mode) {
    int64_t out;
    if (ceil_mode) {
        out = static_cast<int64_t>(
                  std::ceil(static_cast<double>(in + 2 * p - d * (k - 1)) / s)) +
              1;
    } else {
        out = (in + 2 * p - d * (k - 1) - 1) / s + 1;
    }
    return out < 1 ? 1 : out;
}

bool pool_geometry3d(const Tensor& input, const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, bool ceil_mode,
                     PoolGeometry3D* g) {
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dim() != 5 || has_negative_stride(input)) {
        return false;
    }
    g->N = input.sizes()[0];
    g->C = input.sizes()[1];
    g->D_in = input.sizes()[2];
    g->H_in = input.sizes()[3];
    g->W_in = input.sizes()[4];
    g->kD = kernel_size.empty() ? g->D_in : kernel_size[0];
    g->kH = kernel_size.size() > 1 ? kernel_size[1] : g->kD;
    g->kW = kernel_size.size() > 2 ? kernel_size[2] : g->kH;
    g->sD = stride.empty() ? g->kD : stride[0];
    g->sH = stride.size() > 1 ? stride[1] : g->sD;
    g->sW = stride.size() > 2 ? stride[2] : g->sH;
    g->pD = padding.empty() ? 0 : padding[0];
    g->pH = padding.size() > 1 ? padding[1] : g->pD;
    g->pW = padding.size() > 2 ? padding[2] : g->pH;
    g->dD = dilation.empty() ? 1 : dilation[0];
    g->dH = dilation.size() > 1 ? dilation[1] : g->dD;
    g->dW = dilation.size() > 2 ? dilation[2] : g->dH;
    g->D_out = pool_extent(g->D_in, g->kD, g->sD, g->pD, g->dD, ceil_mode);
    g->H_out = pool_extent(g->H_in, g->kH, g->sH, g->pH, g->dH, ceil_mode);
    g->W_out = pool_extent(g->W_in, g->kW, g->sW, g->pW, g->dW, ceil_mode);
    return true;
}

std::vector<int64_t> pool3d_out_shape(const PoolGeometry3D& g) {
    return {g.N, g.C, g.D_out, g.H_out, g.W_out};
}

Tensor avg_pool3d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         bool ceil_mode, bool count_include_pad,
                         ::std::optional<int64_t> divisor_override) {
    static const OpApi api("aclnnAvgPool3d");
    PoolGeometry3D g;
    if (!pool_geometry3d(input, kernel_size, stride, padding, {}, ceil_mode, &g) ||
        !api.valid()) {
        return cpu_fallback::Kernel<"avg_pool3d", sig::avg_pool3d>::call(
            input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override);
    }
    const int index = index_of(input.device());
    Tensor out = empty_on(pool3d_out_shape(g), input.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor(input);
    const AclIntArrayRef kr = args.ints({g.kD, g.kH, g.kW});
    const AclIntArrayRef strr = args.ints({g.sD, g.sH, g.sW});
    const AclIntArrayRef padr = args.ints({g.pD, g.pH, g.pW});
    const AclTensorRef outr = args.tensor(out);
    api.run(index, ir, kr, strr, padr, ceil_mode, count_include_pad,
            divisor_override.value_or(0), outr);
    return out;
}

Tensor avg_pool3d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding, bool ceil_mode,
                                  bool count_include_pad,
                                  ::std::optional<int64_t> divisor_override) {
    static const OpApi api("aclnnAvgPool3dBackward");
    PoolGeometry3D g;
    if (!pool_geometry3d(input, kernel_size, stride, padding, {}, ceil_mode, &g) || !api.valid() ||
        grad_output.dtype() != input.dtype() ||
        grad_output.sizes().vec() != pool3d_out_shape(g)) {
        return cpu_fallback::Kernel<"avg_pool3d_backward", sig::avg_pool3d_backward>::call(
            grad_output, input, kernel_size, stride, padding, ceil_mode, count_include_pad,
            divisor_override);
    }
    const int index = index_of(input.device());
    const Tensor dy = compute_operand(grad_output, input.dtype());
    const Tensor x = compute_operand(input, input.dtype());
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclIntArrayRef kr = args.ints({g.kD, g.kH, g.kW});
    const AclIntArrayRef strr = args.ints({g.sD, g.sH, g.sW});
    const AclIntArrayRef padr = args.ints({g.pD, g.pH, g.pW});
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, kr, strr, padr, ceil_mode, count_include_pad,
            divisor_override.value_or(0), dxr);
    return dx;
}

// Both max-pool forms publish the window indices alongside the values; the
// plain form drops them.
std::tuple<Tensor, Tensor> max_pool3d_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    static const OpApi api("aclnnMaxPool3dWithArgmax");
    PoolGeometry3D g;
    if (!pool_geometry3d(input, kernel_size, stride, padding, dilation, ceil_mode, &g) ||
        !api.valid()) {
        return cpu_fallback::Kernel<"max_pool3d_with_indices",
                                    sig::max_pool3d_with_indices>::call(
            input, kernel_size, stride, padding, dilation, ceil_mode);
    }
    const int index = index_of(input.device());
    const std::vector<int64_t> shape = pool3d_out_shape(g);
    Tensor out = empty_on(shape, input.dtype(), index);
    Tensor idx = empty_on(shape, DType::Int32, index);
    if (out.numel() == 0) return {out, cast_on_device(idx, DType::Int64)};
    AclArgs args;
    const AclTensorRef ir = args.tensor(input);
    const AclIntArrayRef kr = args.ints({g.kD, g.kH, g.kW});
    const AclIntArrayRef strr = args.ints({g.sD, g.sH, g.sW});
    const AclIntArrayRef padr = args.ints({g.pD, g.pH, g.pW});
    const AclIntArrayRef dilr = args.ints({g.dD, g.dH, g.dW});
    const AclTensorRef outr = args.tensor(out);
    const AclTensorRef idxr = args.tensor(idx);
    api.run(index, ir, kr, strr, padr, dilr, ceil_mode, outr, idxr);
    return {out, cast_on_device(idx, DType::Int64)};
}

Tensor max_pool3d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         const std::vector<int64_t>& dilation, bool ceil_mode) {
    PoolGeometry3D g;
    if (!pool_geometry3d(input, kernel_size, stride, padding, dilation, ceil_mode, &g)) {
        return cpu_fallback::Kernel<"max_pool3d", sig::max_pool3d>::call(
            input, kernel_size, stride, padding, dilation, ceil_mode);
    }
    const auto [values, indices] = max_pool3d_indices_kernel(
        input, kernel_size, stride, padding, dilation, ceil_mode);
    (void)indices;
    return values;
}

Tensor max_pool3d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode,
    const std::optional<Tensor>& indices) {
    static const OpApi api("aclnnMaxPool3dWithArgmaxBackward");
    PoolGeometry3D g;
    const bool have_indices = indices.has_value() && indices->device().is_privateuse1();
    if (!pool_geometry3d(input, kernel_size, stride, padding, dilation, ceil_mode, &g) ||
        !api.valid() || !have_indices || grad_output.dtype() != input.dtype() ||
        grad_output.sizes().vec() != pool3d_out_shape(g) ||
        indices->sizes().vec() != grad_output.sizes().vec()) {
        return cpu_fallback::Kernel<"max_pool3d_with_indices_backward",
                                    sig::max_pool3d_with_indices_backward>::call(
            grad_output, input, kernel_size, stride, padding, dilation, ceil_mode, indices);
    }
    const int index = index_of(input.device());
    const DType orig_dtype = input.dtype();
    const DType work_dtype = (orig_dtype == DType::BFloat16) ? DType::Float32 : orig_dtype;
    const Tensor dy = compute_operand(grad_output, work_dtype);
    const Tensor x = compute_operand(input, work_dtype);
    const Tensor idx = indices->dtype() == DType::Int32
                           ? *indices
                           : cast_on_device(*indices, DType::Int32);
    Tensor dx = empty_on(input.sizes().vec(), work_dtype, index);
    if (dx.numel() == 0) {
        return orig_dtype == work_dtype ? dx : empty_on(input.sizes().vec(), orig_dtype, index);
    }
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef idxr = args.tensor(idx);
    const AclIntArrayRef kr = args.ints({g.kD, g.kH, g.kW});
    const AclIntArrayRef strr = args.ints({g.sD, g.sH, g.sW});
    const AclIntArrayRef padr = args.ints({g.pD, g.pH, g.pW});
    const AclIntArrayRef dilr = args.ints({g.dD, g.dH, g.dW});
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, idxr, kr, strr, padr, dilr, ceil_mode, dxr);
    return orig_dtype == work_dtype ? dx : cast_on_device(dx, orig_dtype);
}

// The no-index backward recomputes the window winners and scatters the
// gradient onto them through the argument-maximum path.
Tensor max_pool3d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                  const std::vector<int64_t>& kernel_size,
                                  const std::vector<int64_t>& stride,
                                  const std::vector<int64_t>& padding,
                                  const std::vector<int64_t>& dilation, bool ceil_mode) {
    auto host = [&] {
        return cpu_fallback::Kernel<"max_pool3d_backward", sig::max_pool3d_backward>::call(
            grad_output, input, kernel_size, stride, padding, dilation, ceil_mode);
    };
    if (!input.device().is_privateuse1() || input.dim() != 5 || !is_native_float(input.dtype())) {
        return host();
    }
    const auto [values, indices] =
        max_pool3d_indices_kernel(input, kernel_size, stride, padding, dilation, ceil_mode);
    if (!values.device().is_privateuse1()) return host();
    Tensor grad = max_pool3d_with_indices_backward_kernel(
        grad_output, input, kernel_size, stride, padding, dilation, ceil_mode, indices);
    return grad.device().is_privateuse1() ? grad : host();
}

// -- adaptive pooling -------------------------------------------------------

// ``output_size`` names the spatial size of the result; a zero stands for the
// corresponding input size.
std::vector<int64_t> adaptive_output_size(const Tensor& input,
                                          const std::vector<int64_t>& output_size) {
    std::vector<int64_t> out = output_size;
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] == 0) out[i] = input.sizes()[2 + static_cast<int64_t>(i)];
    }
    return out;
}

// The pooled result of the batched two-dimensional form, or nothing when the
// operand is not one this backend pools.  Every spatial form below reads the
// mean and the maximum through these two helpers, so the geometry is decided
// once.
std::optional<Tensor> adaptive_avg_pool2d_on(const Tensor& input,
                                             const std::vector<int64_t>& output_size) {
    static const OpApi api("aclnnAdaptiveAvgPool2d");
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) || input.dim() != 4 ||
        has_negative_stride(input) || output_size.size() != 2 || !api.valid()) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    const std::vector<int64_t> sizes = adaptive_output_size(input, output_size);
    Tensor out = empty_on({input.sizes()[0], input.sizes()[1], sizes[0], sizes[1]},
                          input.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    api.run(index, ir, sr, outr);
    return out;
}

Tensor adaptive_avg_pool2d_kernel(const Tensor& input,
                                  const std::vector<int64_t>& output_size) {
    if (auto r = adaptive_avg_pool2d_on(input, output_size)) return *r;
    return cpu_fallback::Kernel<"adaptive_avg_pool2d", sig::adaptive_avg_pool2d>::call(
        input, output_size);
}

Tensor adaptive_avg_pool2d_backward_kernel(const Tensor& grad_output, const Tensor& input) {
    static const OpApi api("aclnnAdaptiveAvgPool2dBackward");
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) || input.dim() != 4 ||
        has_negative_stride(input) || has_negative_stride(grad_output) ||
        grad_output.dtype() != input.dtype() || !api.valid()) {
        return cpu_fallback::Kernel<"adaptive_avg_pool2d_backward",
                                    sig::adaptive_avg_pool2d_backward>::call(grad_output, input);
    }
    const int index = index_of(input.device());
    const Tensor dy = compute_operand(grad_output, input.dtype());
    const Tensor x = compute_operand(input, input.dtype());
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCHW);
    const AclTensorRef xr = args.tensor_format(x, ACL_FORMAT_NCHW);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCHW);
    api.run(index, dyr, xr, dxr);
    return dx;
}

// -- max unpooling ----------------------------------------------------------

// The pooled values are laid back at the flat in-plane positions the window
// indices name, over the shape the record kept from before the pooling.
Tensor max_unpool2d_kernel(const Tensor& self, const Tensor& indices,
                           const std::vector<int64_t>& output_size) {
    static const OpApi api("aclnnMaxUnpool2d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 4 ||
        has_negative_stride(self) || has_negative_stride(indices) ||
        !indices.device().is_privateuse1() ||
        (indices.dtype() != DType::Int32 && indices.dtype() != DType::Int64) ||
        indices.sizes().vec() != self.sizes().vec() || output_size.size() != 2 || !api.valid()) {
        return cpu_fallback::Kernel<"max_unpool2d", sig::max_unpool2d>::call(self, indices,
                                                                             output_size);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], output_size[0], output_size[1]},
                          self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef ir = args.tensor(indices);
    const AclIntArrayRef sr = args.ints(output_size);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, ir, sr, outr);
    return out;
}

Tensor max_unpool3d_kernel(const Tensor& self, const Tensor& indices,
                           const std::vector<int64_t>& output_size,
                           const std::vector<int64_t>& stride,
                           const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnMaxUnpool3d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 5 ||
        has_negative_stride(self) || has_negative_stride(indices) ||
        !indices.device().is_privateuse1() ||
        (indices.dtype() != DType::Int32 && indices.dtype() != DType::Int64) ||
        indices.sizes().vec() != self.sizes().vec() || output_size.size() != 3 || !api.valid()) {
        return cpu_fallback::Kernel<"max_unpool3d", sig::max_unpool3d>::call(
            self, indices, output_size, stride, padding);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], output_size[0], output_size[1],
                           output_size[2]},
                          self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef ir = args.tensor(indices);
    const AclIntArrayRef sr = args.ints(output_size);
    const AclIntArrayRef strr = args.ints(stride.empty() ? std::vector<int64_t>{1, 1, 1} : stride);
    const AclIntArrayRef padr = args.ints(padding.empty() ? std::vector<int64_t>{0, 0, 0} : padding);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, ir, sr, strr, padr, outr);
    return out;
}

// The scatter of the forward pass is undone by gathering the gradient at the
// same flat in-plane positions. ``self`` carries no values here: only the
// recorded shape matters, so the freshly allocated gradient stands in for it.
Tensor max_unpool2d_backward_kernel(const Tensor& grad_output, const Tensor& indices,
                                    const std::vector<int64_t>& output_size) {
    static const OpApi api("aclnnMaxUnpool2dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        (grad_output.dim() != 3 && grad_output.dim() != 4) ||
        has_negative_stride(grad_output) || has_negative_stride(indices) ||
        !indices.device().is_privateuse1() ||
        (indices.dtype() != DType::Int32 && indices.dtype() != DType::Int64) ||
        indices.dim() != grad_output.dim() || output_size.size() != 2 ||
        grad_output.size(-2) != output_size[0] || grad_output.size(-1) != output_size[1] ||
        !api.valid()) {
        return cpu_fallback::Kernel<"max_unpool2d_backward", sig::max_unpool2d_backward>::call(
            grad_output, indices, output_size);
    }
    const int index = index_of(grad_output.device());
    Tensor dx = empty_on(indices.sizes().vec(), grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(grad_output);
    const AclTensorRef xr = args.tensor(dx);
    const AclTensorRef ir = args.tensor(indices);
    const AclIntArrayRef orr = args.ints(output_size);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, ir, orr, dxr);
    return dx;
}

Tensor max_unpool3d_backward_kernel(const Tensor& grad_output, const Tensor& indices,
                                    const std::vector<int64_t>& output_size) {
    static const OpApi api("aclnnMaxUnpool3dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        (grad_output.dim() != 4 && grad_output.dim() != 5) ||
        has_negative_stride(grad_output) || has_negative_stride(indices) ||
        !indices.device().is_privateuse1() ||
        (indices.dtype() != DType::Int32 && indices.dtype() != DType::Int64) ||
        indices.dim() != grad_output.dim() || output_size.size() != 3 ||
        grad_output.size(-3) != output_size[0] || grad_output.size(-2) != output_size[1] ||
        grad_output.size(-1) != output_size[2] || !api.valid()) {
        return cpu_fallback::Kernel<"max_unpool3d_backward", sig::max_unpool3d_backward>::call(
            grad_output, indices, output_size);
    }
    const int index = index_of(grad_output.device());
    Tensor dx = empty_on(indices.sizes().vec(), grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(grad_output);
    const AclTensorRef xr = args.tensor(dx);
    const AclTensorRef ir = args.tensor(indices);
    const AclIntArrayRef orr = args.ints(output_size);
    // The window geometry is only length-checked; unit steps and no padding are
    // the neutral choice for a gather that reuses recorded positions.
    const AclIntArrayRef strr = args.ints(std::vector<int64_t>{1, 1, 1});
    const AclIntArrayRef padr = args.ints(std::vector<int64_t>{0, 0, 0});
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, ir, orr, strr, padr, dxr);
    return dx;
}

// -- pooling in one dimension ------------------------------------------------

// A one-dimensional window is the two-dimensional window one row tall; the
// operand gains a unit height axis and loses it again after the pooling.
struct PoolGeometry1D {
    int64_t N = 0, C = 0, L = 0;
    int64_t k = 0, s = 0, p = 0, d = 1;
    int64_t L_out = 0;
    bool batched = true;
};

bool pool_geometry1d(const Tensor& input, const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& dilation, bool ceil_mode, PoolGeometry1D* g) {
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        (input.dim() != 2 && input.dim() != 3) || has_negative_stride(input)) {
        return false;
    }
    const int64_t nd = input.dim();
    g->batched = nd == 3;
    g->N = g->batched ? input.sizes()[0] : 1;
    g->C = input.sizes()[static_cast<size_t>(nd - 2)];
    g->L = input.sizes()[static_cast<size_t>(nd - 1)];
    g->k = kernel_size.empty() ? g->L : kernel_size[0];
    g->s = stride.empty() ? g->k : stride[0];
    g->p = padding.empty() ? 0 : padding[0];
    g->d = dilation.empty() ? 1 : dilation[0];
    if (ceil_mode) {
        g->L_out =
            static_cast<int64_t>(std::ceil(static_cast<double>(g->L + 2 * g->p - g->d * (g->k - 1)) /
                                           static_cast<double>(g->s))) +
            1;
    } else {
        g->L_out = (g->L + 2 * g->p - g->d * (g->k - 1) - 1) / g->s + 1;
    }
    if (g->L_out < 1) g->L_out = 1;
    return true;
}

bool native_pool1d(const PoolGeometry1D& g, const OpApi& api, bool needs_dilation) {
    return api.valid() && g.k > 0 && g.s > 0 && (!needs_dilation || g.d > 0);
}

std::vector<int64_t> pool1d_shape(const PoolGeometry1D& g) {
    return g.batched ? std::vector<int64_t>{g.N, g.C, g.L_out}
                     : std::vector<int64_t>{g.C, g.L_out};
}

Tensor avg_pool1d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         bool ceil_mode, bool count_include_pad) {
    static const OpApi api("aclnnAvgPool2d");
    PoolGeometry1D g;
    if (!pool_geometry1d(input, kernel_size, stride, padding, {1}, ceil_mode, &g) ||
        !native_pool1d(g, api, false)) {
        return cpu_fallback::Kernel<"avg_pool1d", sig::avg_pool1d>::call(
            input, kernel_size, stride, padding, ceil_mode, count_include_pad);
    }
    const int index = index_of(input.device());
    const Tensor x = input.is_contiguous()
                         ? input
                         : contiguous_on_device(input);
    const Tensor x4 = x.view({g.N, g.C, 1, g.L});
    Tensor out = empty_on({g.N, g.C, 1, g.L_out}, input.dtype(), index);
    if (out.numel() == 0) return out.view(pool1d_shape(g));
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(x4, ACL_FORMAT_NCHW);
    const AclIntArrayRef kr = args.ints({1, g.k});
    const AclIntArrayRef strr = args.ints({1, g.s});
    const AclIntArrayRef padr = args.ints({0, g.p});
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    api.run(index, ir, kr, strr, padr, ceil_mode, count_include_pad, 0, 0, outr);
    return out.view(pool1d_shape(g));
}

std::optional<std::tuple<Tensor, Tensor>> max_pool1d_on(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    static const OpApi api("aclnnMaxPool2dWithIndices");
    PoolGeometry1D g;
    if (!pool_geometry1d(input, kernel_size, stride, padding, dilation, ceil_mode, &g) ||
        !native_pool1d(g, api, true)) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    const Tensor x4 = x.view({g.N, g.C, 1, g.L});
    Tensor out = empty_on({g.N, g.C, 1, g.L_out}, input.dtype(), index);
    Tensor idx = empty_on({g.N, g.C, 1, g.L_out}, DType::Int32, index);
    if (out.numel() == 0) {
        idx = cast_on_device(idx, DType::Int64);
        return std::make_tuple(out.view(pool1d_shape(g)), idx.view(pool1d_shape(g)));
    }
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(x4, ACL_FORMAT_NCHW);
    const AclIntArrayRef kr = args.ints({1, g.k});
    const AclIntArrayRef strr = args.ints({1, g.s});
    const AclIntArrayRef padr = args.ints({0, g.p});
    const AclIntArrayRef dilr = args.ints({1, g.d});
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    const AclTensorRef idxr = args.tensor_format(idx, ACL_FORMAT_NCHW);
    api.run(index, ir, kr, strr, padr, dilr, ceil_mode, outr, idxr);
    idx = cast_on_device(idx, DType::Int64);
    return std::make_tuple(out.view(pool1d_shape(g)), idx.view(pool1d_shape(g)));
}

Tensor max_pool1d_kernel(const Tensor& input, const std::vector<int64_t>& kernel_size,
                         const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                         const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (auto r = max_pool1d_on(input, kernel_size, stride, padding, dilation, ceil_mode)) {
        return std::get<0>(*r);
    }
    return cpu_fallback::Kernel<"max_pool1d", sig::max_pool1d>::call(
        input, kernel_size, stride, padding, dilation, ceil_mode);
}

std::tuple<Tensor, Tensor> max_pool1d_indices_kernel(const Tensor& input,
                                                     const std::vector<int64_t>& kernel_size,
                                                     const std::vector<int64_t>& stride,
                                                     const std::vector<int64_t>& padding,
                                                     const std::vector<int64_t>& dilation,
                                                     bool ceil_mode) {
    if (auto r = max_pool1d_on(input, kernel_size, stride, padding, dilation, ceil_mode)) {
        return *r;
    }
    return cpu_fallback::Kernel<"max_pool1d_with_indices",
                                sig::max_pool1d_with_indices>::call(
        input, kernel_size, stride, padding, dilation, ceil_mode);
}

// -- adaptive pooling in three dimensions ------------------------------------

// The device body both three-dimensional average-pool spellings share; the
// caller supplies its own host fallback.  The device operator pools a batched
// operand and an unbatched one alike, so the four-dimensional form is given a
// leading extent of one and its result narrowed back.
std::optional<Tensor> adaptive_avg_pool3d_on(const Tensor& input,
                                             const std::vector<int64_t>& output_size) {
    static const OpApi api("aclnnAdaptiveAvgPool3d");
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        !(input.dim() == 5 || input.dim() == 4) || has_negative_stride(input) ||
        output_size.size() != 3 || !api.valid()) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    const bool unbatched = input.dim() == 4;
    const Tensor x = unbatched
        ? input.reshape({1, input.sizes()[0], input.sizes()[1], input.sizes()[2],
                         input.sizes()[3]})
        : input;
    const std::vector<int64_t> sizes = adaptive_output_size(x, output_size);
    Tensor out = empty_on({x.sizes()[0], x.sizes()[1], sizes[0], sizes[1], sizes[2]},
                          input.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(x, ACL_FORMAT_NCDHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCDHW);
    api.run(index, ir, sr, outr);
    if (!unbatched) return out;
    return out.reshape({out.sizes()[1], out.sizes()[2], out.sizes()[3], out.sizes()[4]});
}

std::optional<Tensor> adaptive_avg_pool3d_backward_on(const Tensor& grad_output,
                                                      const Tensor& input) {
    static const OpApi api("aclnnAdaptiveAvgPool3dBackward");
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        !(input.dim() == 5 || input.dim() == 4) || input.dim() != grad_output.dim() ||
        has_negative_stride(input) || has_negative_stride(grad_output) ||
        grad_output.dtype() != input.dtype() || !api.valid()) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    const bool unbatched = input.dim() == 4;
    // The device operator reads the same rank it is given, so the unbatched
    // pair is lifted to the batched layout and the gradient narrowed back.
    auto batched = [](const Tensor& t) {
        return t.dim() == 4 ? t.reshape({1, t.sizes()[0], t.sizes()[1], t.sizes()[2],
                                         t.sizes()[3]})
                            : t;
    };
    const Tensor x = batched(input);
    const Tensor dy = compute_operand(batched(grad_output), input.dtype());
    Tensor dx = empty_on(x.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCDHW);
    const AclTensorRef xr = args.tensor_format(x, ACL_FORMAT_NCDHW);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCDHW);
    api.run(index, dyr, xr, dxr);
    if (!unbatched) return dx;
    return dx.reshape({dx.sizes()[1], dx.sizes()[2], dx.sizes()[3], dx.sizes()[4]});
}

Tensor adaptive_avg_pool3d_kernel(const Tensor& input, const std::vector<int64_t>& output_size) {
    if (auto r = adaptive_avg_pool3d_on(input, output_size)) return *r;
    return cpu_fallback::Kernel<"_adaptive_avg_pool3d", sig::_adaptive_avg_pool3d>::call(
        input, output_size);
}

Tensor adaptive_avg_pool3d_backward_kernel(const Tensor& grad_output, const Tensor& input) {
    if (auto r = adaptive_avg_pool3d_backward_on(grad_output, input)) return *r;
    return cpu_fallback::Kernel<"_adaptive_avg_pool3d_backward",
                                sig::_adaptive_avg_pool3d_backward>::call(grad_output, input);
}

Tensor adaptive_avg_pool3d_op_kernel(const Tensor& input,
                                     const std::vector<int64_t>& output_size) {
    if (auto r = adaptive_avg_pool3d_on(input, output_size)) return *r;
    return cpu_fallback::Kernel<"adaptive_avg_pool3d", sig::adaptive_avg_pool3d>::call(
        input, output_size);
}

Tensor adaptive_avg_pool3d_backward_op_kernel(const Tensor& grad_output, const Tensor& input) {
    if (auto r = adaptive_avg_pool3d_backward_on(grad_output, input)) return *r;
    return cpu_fallback::Kernel<"adaptive_avg_pool3d_backward",
                                sig::adaptive_avg_pool3d_backward>::call(grad_output, input);
}

// The pooled values together with the in-plane position of every maximum.
// CANN 9.x aclnnAdaptiveMaxPool2d writes the indices as 64-bit integers.
std::optional<std::pair<Tensor, Tensor>> adaptive_max_pool2d_on(
        const Tensor& input, const std::vector<int64_t>& output_size) {
    static const OpApi api("aclnnAdaptiveMaxPool2d");
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) || input.dim() != 4 ||
        has_negative_stride(input) || output_size.size() != 2 || !api.valid()) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    const std::vector<int64_t> sizes = adaptive_output_size(input, output_size);
    const std::vector<int64_t> shape = {input.sizes()[0], input.sizes()[1], sizes[0], sizes[1]};
    Tensor out = empty_on(shape, input.dtype(), index);
    Tensor idx = empty_on(shape, DType::Int64, index);
    if (out.numel() == 0) return std::make_pair(out, idx);
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    const AclTensorRef idxr = args.tensor_format(idx, ACL_FORMAT_NCHW);
    api.run(index, ir, sr, outr, idxr);
    return std::make_pair(out, idx);
}

Tensor adaptive_max_pool2d_kernel(const Tensor& input, const std::vector<int64_t>& output_size) {
    if (auto r = adaptive_max_pool2d_on(input, output_size)) return r->first;
    return cpu_fallback::Kernel<"adaptive_max_pool2d", sig::adaptive_max_pool2d>::call(
        input, output_size);
}

std::tuple<Tensor, Tensor> adaptive_max_pool2d_indices_kernel(
    const Tensor& input, const std::vector<int64_t>& output_size) {
    if (auto r = adaptive_max_pool2d_on(input, output_size)) {
        return {r->first, r->second};
    }
    return cpu_fallback::Kernel<"adaptive_max_pool2d_with_indices",
                                sig::adaptive_max_pool2d_with_indices>::call(input, output_size);
}

// The batched two-dimensional form above also defines the one-dimensional
// one: the missing height is a view with a single entry, so the mean, the
// maximum and the reported positions all come from the same operator.  An
// unbatched [C, L] operand takes a leading batch of one, again as a view.
std::optional<Tensor> pool1d_as_2d(const Tensor& self) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        (self.dim() != 2 && self.dim() != 3) || has_negative_stride(self)) {
        return std::nullopt;
    }
    Tensor x = self.unsqueeze(-2);
    return x.dim() == 3 ? x.unsqueeze(0) : x;
}

std::vector<int64_t> pool1d_result_shape(const Tensor& self, int64_t length) {
    return self.dim() == 3 ? std::vector<int64_t>{self.sizes()[0], self.sizes()[1], length}
                           : std::vector<int64_t>{self.sizes()[0], length};
}

Tensor adaptive_avg_pool1d_kernel(const Tensor& self, const std::vector<int64_t>& output_size) {
    if (output_size.size() == 1) {
        if (auto x = pool1d_as_2d(self)) {
            if (auto pooled = adaptive_avg_pool2d_on(*x, {1, output_size[0]})) {
                return pooled->reshape(pool1d_result_shape(self, pooled->sizes()[3]));
            }
        }
    }
    return cpu_fallback::Kernel<"adaptive_avg_pool1d", sig::adaptive_avg_pool1d>::call(
        self, output_size);
}

std::tuple<Tensor, Tensor> adaptive_max_pool1d_kernel(const Tensor& self,
                                                     const std::vector<int64_t>& output_size) {
    if (output_size.size() == 1) {
        if (auto x = pool1d_as_2d(self)) {
            if (auto pooled = adaptive_max_pool2d_on(*x, {1, output_size[0]})) {
                const std::vector<int64_t> shape =
                    pool1d_result_shape(self, pooled->first.sizes()[3]);
                return {pooled->first.reshape(shape), pooled->second.reshape(shape)};
            }
        }
    }
    return cpu_fallback::Kernel<"adaptive_max_pool1d", sig::adaptive_max_pool1d>::call(
        self, output_size);
}

std::tuple<Tensor, Tensor> adaptive_max_pool3d_kernel(const Tensor& input,
                                                     const std::vector<int64_t>& output_size) {
    static const OpApi api("aclnnAdaptiveMaxPool3d");
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) || input.dim() != 5 ||
        has_negative_stride(input) || output_size.size() != 3 || !api.valid()) {
        return cpu_fallback::Kernel<"adaptive_max_pool3d", sig::adaptive_max_pool3d>::call(
            input, output_size);
    }
    const int index = index_of(input.device());
    const std::vector<int64_t> sizes = adaptive_output_size(input, output_size);
    const std::vector<int64_t> shape = {input.sizes()[0], input.sizes()[1],
                                        sizes[0], sizes[1], sizes[2]};
    Tensor out = empty_on(shape, input.dtype(), index);
    // CANN 9.x aclnnAdaptiveMaxPool3d requires Int32 indices (unlike 2d which requires Int64).
    Tensor idx = empty_on(shape, DType::Int32, index);
    if (out.numel() == 0) return {out, cast_on_device(idx, DType::Int64)};
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCDHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCDHW);
    const AclTensorRef idxr = args.tensor_format(idx, ACL_FORMAT_NCDHW);
    api.run(index, ir, sr, outr, idxr);
    return {out, cast_on_device(idx, DType::Int64)};
}

// The gradient reuses the forward geometry, so the positions are recomputed
// from the same operand rather than carried in the signature.
Tensor adaptive_max_pool2d_backward_kernel(const Tensor& grad_output, const Tensor& input) {
    static const OpApi api("aclnnAdaptiveMaxPool2dBackward");
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) || input.dim() != 4 ||
        has_negative_stride(input) || has_negative_stride(grad_output) ||
        !grad_output.device().is_privateuse1() || grad_output.dtype() != input.dtype() ||
        grad_output.dim() != 4 || !api.valid()) {
        return cpu_fallback::Kernel<"adaptive_max_pool2d_backward",
                                    sig::adaptive_max_pool2d_backward>::call(grad_output, input);
    }
    const auto pooled = adaptive_max_pool2d_on(
        input, {grad_output.sizes()[2], grad_output.sizes()[3]});
    if (!pooled) {
        return cpu_fallback::Kernel<"adaptive_max_pool2d_backward",
                                    sig::adaptive_max_pool2d_backward>::call(grad_output, input);
    }
    const int index = index_of(input.device());
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(grad_output, ACL_FORMAT_NCHW);
    const AclTensorRef xr = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclTensorRef idxr = args.tensor_format(pooled->second, ACL_FORMAT_NCHW);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCHW);
    api.run(index, dyr, xr, idxr, dxr);
    return dx;
}

// The indices-carrying backward reads the positions the forward reported, so
// the pool does not have to be recomputed.
Tensor adaptive_max_pool2d_with_indices_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& output_size,
    const Tensor& indices) {
    static const OpApi api("aclnnAdaptiveMaxPool2dBackward");
    const bool narrow_indices =
        indices.dtype() == DType::Int32 || indices.dtype() == DType::Int64;
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) || input.dim() != 4 ||
        output_size.size() != 2 || has_negative_stride(input) ||
        has_negative_stride(grad_output) || !grad_output.device().is_privateuse1() ||
        grad_output.dtype() != input.dtype() || grad_output.dim() != 4 ||
        !indices.device().is_privateuse1() || !narrow_indices || !api.valid()) {
        return cpu_fallback::Kernel<"adaptive_max_pool2d_with_indices_backward",
                                    sig::adaptive_max_pool2d_with_indices_backward>::call(
            grad_output, input, output_size, indices);
    }
    const int index = index_of(input.device());
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    const Tensor idx = indices.dtype() == DType::Int64 ? indices
                                                      : cast_on_device(indices, DType::Int64);
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(grad_output, ACL_FORMAT_NCHW);
    const AclTensorRef xr = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclTensorRef idxr = args.tensor_format(idx, ACL_FORMAT_NCHW);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCHW);
    api.run(index, dyr, xr, idxr, dxr);
    return dx;
}

Tensor adaptive_max_pool3d_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                           const Tensor& indices) {
    static const OpApi api("aclnnAdaptiveMaxPool3dBackward");
    const bool narrow_indices =
        indices.dtype() == DType::Int32 || indices.dtype() == DType::Int64;
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) || input.dim() != 5 ||
        has_negative_stride(input) || has_negative_stride(grad_output) ||
        !grad_output.device().is_privateuse1() || grad_output.dtype() != input.dtype() ||
        grad_output.dim() != 5 || !indices.device().is_privateuse1() || !narrow_indices ||
        !api.valid()) {
        return cpu_fallback::Kernel<"adaptive_max_pool3d_backward",
                                    sig::adaptive_max_pool3d_backward>::call(
            grad_output, input, indices);
    }
    const int index = index_of(input.device());
    // CANN 9.x aclnnAdaptiveMaxPool3dBackward expects Int32 indices (matching forward).
    const Tensor idx = indices.dtype() == DType::Int32 ? indices
                                                      : cast_on_device(indices, DType::Int32);
    Tensor dx = empty_on(input.sizes().vec(), input.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(grad_output, ACL_FORMAT_NCDHW);
    const AclTensorRef xr = args.tensor_format(input, ACL_FORMAT_NCDHW);
    const AclTensorRef idxr = args.tensor_format(idx, ACL_FORMAT_NCDHW);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCDHW);
    api.run(index, dyr, xr, idxr, dxr);
    return dx;
}

// -- upsampling -------------------------------------------------------------

// The two size components an upsampling operator reads.
std::vector<int64_t> upsample_output_size(const Tensor& self,
                                          const std::vector<int64_t>& output_size) {
    if (output_size.size() == 2) return output_size;
    return {self.sizes()[2], self.sizes()[3]};
}

const OpApi& upsample_nearest2d_v2_api() {
    static const OpApi v2_api("aclnnUpsampleNearest2dV2");
    return v2_api;
}

Tensor upsample_nearest2d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 std::optional<double> scales_h, std::optional<double> scales_w) {
    const OpApi& v2_api = upsample_nearest2d_v2_api();
    static const OpApi api("aclnnUpsampleNearest2d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 4 ||
        has_negative_stride(self) || output_size.size() != 2) {
        return cpu_fallback::Kernel<"upsample_nearest2d", sig::upsample_nearest2d>::call(
            self, output_size, scales_h, scales_w);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size(self, output_size);
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], sizes[0], sizes[1]}, self.dtype(),
                          index);
    if (out.numel() == 0) return out;
    if (v2_api.valid()) {
        AclArgs args;
        const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCHW);
        const AclIntArrayRef sr = args.ints(sizes);
        const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
        v2_api.run(index, ir, sr, scales_h.value_or(0.0), scales_w.value_or(0.0), outr);
        return out;
    }
    if (!api.valid()) {
        return cpu_fallback::Kernel<"upsample_nearest2d", sig::upsample_nearest2d>::call(
            self, output_size, scales_h, scales_w);
    }
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    api.run(index, ir, sr, outr);
    return out;
}

const OpApi& upsample_nearest2d_backward_api() {
    static const OpApi api("aclnnUpsampleNearest2dBackward");
    return api;
}

Tensor upsample_nearest2d_backward_kernel(const Tensor& grad_output,
                                          const std::vector<int64_t>& output_size,
                                          const std::vector<int64_t>& input_size,
                                          std::optional<double> scales_h,
                                          std::optional<double> scales_w) {
    const OpApi& api = upsample_nearest2d_backward_api();
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 4 || has_negative_stride(grad_output) || input_size.size() != 4 ||
        output_size.size() != 2 || !api.valid()) {
        return cpu_fallback::Kernel<"upsample_nearest2d_backward",
                                    sig::upsample_nearest2d_backward>::call(
            grad_output, output_size, input_size, scales_h, scales_w);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCHW);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCHW);
    api.run(index, dyr, osr, isr, scales_h.value_or(0.0), scales_w.value_or(0.0), dxr);
    return dx;
}

Tensor upsample_bilinear2d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                  bool align_corners, std::optional<double> scales_h,
                                  std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleBilinear2d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 4 ||
        has_negative_stride(self) || output_size.size() != 2 || !api.valid()) {
        return cpu_fallback::Kernel<"upsample_bilinear2d", sig::upsample_bilinear2d>::call(
            self, output_size, align_corners, scales_h, scales_w);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size(self, output_size);
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], sizes[0], sizes[1]}, self.dtype(),
                          index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    api.run(index, ir, sr, align_corners, scales_h.value_or(0.0), scales_w.value_or(0.0), outr);
    return out;
}

Tensor upsample_bilinear2d_backward_kernel(const Tensor& grad_output,
                                           const std::vector<int64_t>& output_size,
                                           const std::vector<int64_t>& input_size,
                                           bool align_corners, std::optional<double> scales_h,
                                           std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleBilinear2dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 4 || has_negative_stride(grad_output) || input_size.size() != 4 ||
        output_size.size() != 2 || !api.valid()) {
        return cpu_fallback::Kernel<"upsample_bilinear2d_backward",
                                    sig::upsample_bilinear2d_backward>::call(
            grad_output, output_size, input_size, align_corners, scales_h, scales_w);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCHW);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCHW);
    api.run(index, dyr, osr, isr, align_corners, scales_h.value_or(0.0), scales_w.value_or(0.0),
            dxr);
    return dx;
}

// -- embedding ---------------------------------------------------------------

const OpApi& embedding_api() {
    static const OpApi api("aclnnEmbedding");
    return api;
}

Tensor embedding_kernel(const Tensor& weight, const Tensor& indices, int64_t padding_idx,
                        bool scale_grad_by_freq, bool sparse) {
    if (!weight.device().is_privateuse1() || !indices.device().is_privateuse1() ||
        !is_native_float(weight.dtype()) || weight.dim() < 1 ||
        has_negative_stride(weight) || has_negative_stride(indices) ||
        !embedding_api().valid()) {
        return cpu_fallback::Kernel<"embedding", sig::embedding>::call(
            weight, indices, padding_idx, scale_grad_by_freq, sparse);
    }
    const int index = index_of(weight.device());
    const DType dtype = weight.dtype();
    std::vector<int64_t> out_shape = indices.sizes().vec();
    int64_t row_cols = 1;
    for (int64_t i = 1; i < weight.dim(); ++i) {
        out_shape.push_back(weight.sizes()[i]);
        row_cols *= weight.sizes()[i];
    }
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    if (indices.dim() <= 2 && weight.dim() == 2) {
        AclArgs args;
        const AclTensorRef wr = args.tensor(weight);
        const AclTensorRef ir = args.tensor(indices);
        const AclTensorRef outr = args.tensor(out);
        embedding_api().run(index, wr, ir, outr);
        return out;
    }
    // Flatten arbitrary-rank indices to 1-D (and multi-axis weights to 2-D) so
    // aclnnEmbedding handles 3-D/4-D+ codebook lookups natively with zero copy.
    const Tensor idx_c = indices.is_contiguous() ? indices : contiguous_on_device(indices);
    const Tensor idx_1d = idx_c.view({idx_c.numel()});
    const Tensor w_c = weight.is_contiguous() ? weight : contiguous_on_device(weight);
    const Tensor w_2d = weight.dim() == 2 ? w_c : w_c.view({weight.size(0), row_cols});
    const Tensor out_2d = out.view({idx_c.numel(), row_cols});
    AclArgs args;
    const AclTensorRef wr = args.tensor(w_2d);
    const AclTensorRef ir = args.tensor(idx_1d);
    const AclTensorRef outr = args.tensor(out_2d);
    embedding_api().run(index, wr, ir, outr);
    return out;
}

// The gradient of a dense index lookup accumulates the incoming rows at the
// weights the indices name, which is one operator over the whole table.
Tensor embedding_dense_backward_kernel(const Tensor& grad_output, const Tensor& indices,
                                       int64_t num_weights, int64_t padding_idx,
                                       bool scale_grad_by_freq) {
    static const OpApi api("aclnnEmbeddingDenseBackward");
    const bool native = grad_output.device().is_privateuse1() &&
                        indices.device().is_privateuse1() &&
                        is_native_float(grad_output.dtype()) &&
                        (indices.dtype() == DType::Int64 || indices.dtype() == DType::Int32) &&
                        grad_output.dim() >= 1 && num_weights > 0 &&
                        !has_negative_stride(grad_output) && !has_negative_stride(indices) &&
                        api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"embedding_dense_backward",
                                    sig::embedding_dense_backward>::call(
            grad_output, indices, num_weights, padding_idx, scale_grad_by_freq);
    }
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const int64_t cols = grad_output.sizes()[static_cast<size_t>(grad_output.dim() - 1)];
    const std::vector<int64_t> shape = {num_weights, cols};
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    Tensor g_in = grad_output;
    Tensor i_in = indices;
    if (indices.dim() > 2 || grad_output.dim() > kMaxAclDims) {
        const Tensor idx_c = indices.is_contiguous() ? indices : contiguous_on_device(indices);
        const Tensor grad_c =
            grad_output.is_contiguous() ? grad_output : contiguous_on_device(grad_output);
        i_in = idx_c.view({idx_c.numel()});
        g_in = grad_c.view({idx_c.numel(), cols});
    }
    AclArgs args;
    const AclTensorRef gr = args.tensor(g_in);
    const AclTensorRef ir = args.tensor(i_in);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, gr, ir, num_weights, padding_idx, scale_grad_by_freq, outr);
    return out;
}

// The dispatcher-facing lookup gradient: the dense accumulation above covers
// the default case, while sparse gradients keep their host path.
Tensor embedding_backward_kernel(const Tensor& grad_output, const Tensor& indices,
                                 int64_t num_weights, int64_t padding_idx,
                                 bool scale_grad_by_freq, bool sparse) {
    if (sparse) {
        return cpu_fallback::Kernel<"embedding_backward", sig::embedding_backward>::call(
            grad_output, indices, num_weights, padding_idx, scale_grad_by_freq, sparse);
    }
    return embedding_dense_backward_kernel(grad_output, indices, num_weights, padding_idx,
                                           scale_grad_by_freq);
}

// -- grid sampling -----------------------------------------------------------

Tensor grid_sampler_2d_kernel(const Tensor& input, const Tensor& grid,
                              int64_t interpolation_mode, int64_t padding_mode,
                              bool align_corners) {
    static const OpApi api("aclnnGridSampler2D");
    const bool native = input.device().is_privateuse1() && grid.device().is_privateuse1() &&
                        is_native_float(input.dtype()) && input.dtype() == grid.dtype() &&
                        input.dim() == 4 && grid.dim() == 4 && grid.sizes()[3] == 2 &&
                        grid.sizes()[0] == input.sizes()[0] &&
                        !has_negative_stride(input) && !has_negative_stride(grid) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"grid_sampler_2d", sig::grid_sampler_2d>::call(
            input, grid, interpolation_mode, padding_mode, align_corners);
    }
    const int index = index_of(input.device());
    Tensor out = empty_on({input.sizes()[0], input.sizes()[1], grid.sizes()[1], grid.sizes()[2]},
                          input.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclTensorRef gr = args.tensor(grid);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    api.run(index, ir, gr, interpolation_mode, padding_mode, align_corners, outr);
    return out;
}

Tensor grid_sampler_3d_kernel(const Tensor& input, const Tensor& grid,
                              int64_t interpolation_mode, int64_t padding_mode,
                              bool align_corners) {
    static const OpApi api("aclnnGridSampler3D");
    const bool native = input.device().is_privateuse1() && grid.device().is_privateuse1() &&
                        is_native_float(input.dtype()) && input.dtype() == grid.dtype() &&
                        input.dim() == 5 && grid.dim() == 5 && grid.sizes()[4] == 3 &&
                        grid.sizes()[0] == input.sizes()[0] &&
                        !has_negative_stride(input) && !has_negative_stride(grid) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"grid_sampler_3d", sig::grid_sampler_3d>::call(
            input, grid, interpolation_mode, padding_mode, align_corners);
    }
    const int index = index_of(input.device());
    Tensor out = empty_on({input.sizes()[0], input.sizes()[1], grid.sizes()[1], grid.sizes()[2],
                           grid.sizes()[3]},
                          input.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCDHW);
    const AclTensorRef gr = args.tensor(grid);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCDHW);
    api.run(index, ir, gr, interpolation_mode, padding_mode, align_corners, outr);
    return out;
}

// The backward pass answers both operand gradients in one launch; the mask
// says which of the two the caller needs and the other keeps no contents.
std::tuple<Tensor, Tensor> grid_sampler_backward_pair(
    const Tensor& grad_output, const Tensor& input, const Tensor& grid, int64_t interpolation_mode,
    int64_t padding_mode, bool align_corners, const std::vector<bool>& output_mask,
    const OpApi& api) {
    if (!grad_output.device().is_privateuse1() || !input.device().is_privateuse1() ||
        !grid.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dtype() != grid.dtype() || grad_output.dtype() != input.dtype() ||
        has_negative_stride(grad_output) || has_negative_stride(input) ||
        has_negative_stride(grid) || !api.valid()) {
        return {Tensor(), Tensor()};
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    Tensor dinput = empty_on(input.sizes().vec(), dtype, index);
    Tensor dgrid = empty_on(grid.sizes().vec(), dtype, index);
    if (grad_output.numel() == 0) return {dinput, dgrid};
    AclArgs args;
    const AclTensorRef gor = args.tensor(grad_output);
    const AclTensorRef ir = args.tensor_format(input, input.dim() == 5 ? ACL_FORMAT_NCDHW
                                                                      : ACL_FORMAT_NCHW);
    const AclTensorRef gr = args.tensor(grid);
    const AclBoolArrayRef mask = args.bools(output_mask);
    const AclTensorRef dir = args.tensor(dinput);
    const AclTensorRef dgr = args.tensor(dgrid);
    api.run(index, gor, ir, gr, interpolation_mode, padding_mode, align_corners, mask, dir, dgr);
    return {dinput, dgrid};
}

std::tuple<Tensor, Tensor> grid_sampler_2d_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& grid, int64_t interpolation_mode,
    int64_t padding_mode, bool align_corners, const std::vector<bool>& output_mask) {
    static const OpApi api("aclnnGridSampler2DBackward");
    if (input.dim() == 4 && grid.dim() == 4) {
        auto answers = grid_sampler_backward_pair(grad_output, input, grid, interpolation_mode,
                                                  padding_mode, align_corners, output_mask, api);
        if (std::get<0>(answers).defined()) return answers;
    }
    return cpu_fallback::Kernel<"grid_sampler_2d_backward", sig::grid_sampler_2d_backward>::call(
        grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask);
}

std::tuple<Tensor, Tensor> grid_sampler_3d_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const Tensor& grid, int64_t interpolation_mode,
    int64_t padding_mode, bool align_corners, const std::vector<bool>& output_mask) {
    static const OpApi api("aclnnGridSampler3DBackward");
    if (input.dim() == 5 && grid.dim() == 5) {
        auto answers = grid_sampler_backward_pair(grad_output, input, grid, interpolation_mode,
                                                  padding_mode, align_corners, output_mask, api);
        if (std::get<0>(answers).defined()) return answers;
    }
    return cpu_fallback::Kernel<"grid_sampler_3d_backward", sig::grid_sampler_3d_backward>::call(
        grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask);
}

// -- exact nearest upsampling -----------------------------------------------

// On a power-of-two integer upscale, both nearest modes assign the same run
// of output pixels to each source pixel. Keep the half-pixel index arithmetic
// within the range where float32 represents it exactly.
bool nearest_exact_matches_nearest(int64_t input_size, int64_t output_size,
                                   std::optional<double> scale) {
    if (input_size <= 0 || output_size < input_size || output_size > (1 << 23) ||
        output_size % input_size != 0) {
        return false;
    }
    const int64_t run = output_size / input_size;
    return (run & (run - 1)) == 0 && (!scale.has_value() || *scale == run);
}

Tensor upsample_nearest_exact2d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales_h,
                                       std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleNearestExact2d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 4 ||
        has_negative_stride(self) || output_size.size() != 2 || !api.valid()) {
        return cpu_fallback::Kernel<"_upsample_nearest_exact2d",
                                    sig::_upsample_nearest_exact2d>::call(
            self, output_size, scales_h, scales_w);
    }
    if (upsample_nearest2d_v2_api().valid() &&
        nearest_exact_matches_nearest(self.size(2), output_size[0], scales_h) &&
        nearest_exact_matches_nearest(self.size(3), output_size[1], scales_w)) {
        return upsample_nearest2d_kernel(self, output_size, scales_h, scales_w);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size(self, output_size);
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], sizes[0], sizes[1]}, self.dtype(),
                          index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    api.run(index, ir, sr, scales_h.value_or(0.0), scales_w.value_or(0.0), outr);
    return out;
}

Tensor upsample_nearest_exact2d_backward_kernel(const Tensor& grad_output,
                                                const std::vector<int64_t>& output_size,
                                                const std::vector<int64_t>& input_size,
                                                std::optional<double> scales_h,
                                                std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleNearestExact2dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 4 || has_negative_stride(grad_output) || input_size.size() != 4 ||
        output_size.size() != 2 || !api.valid()) {
        return cpu_fallback::Kernel<"_upsample_nearest_exact2d_backward",
                                    sig::_upsample_nearest_exact2d_backward>::call(
            grad_output, output_size, input_size, scales_h, scales_w);
    }
    if (upsample_nearest2d_backward_api().valid() &&
        nearest_exact_matches_nearest(input_size[2], output_size[0], scales_h) &&
        nearest_exact_matches_nearest(input_size[3], output_size[1], scales_w)) {
        return upsample_nearest2d_backward_kernel(
            grad_output, output_size, input_size, scales_h, scales_w);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCHW);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCHW);
    api.run(index, dyr, osr, isr, scales_h.value_or(0.0), scales_w.value_or(0.0), dxr);
    return dx;
}

// -- upsampling in one and three dimensions -----------------------------------

// The length components an upsampling operator reads when the caller names
// none: the input's own extents.
std::vector<int64_t> upsample_input_size1d(const Tensor& self) {
    return {self.sizes()[2]};
}

std::vector<int64_t> upsample_input_size3d(const Tensor& self) {
    return {self.sizes()[2], self.sizes()[3], self.sizes()[4]};
}

std::vector<int64_t> upsample_output_size1d(const Tensor& self,
                                            const std::vector<int64_t>& output_size) {
    if (output_size.size() == 1) return output_size;
    return upsample_input_size1d(self);
}

std::vector<int64_t> upsample_output_size3d(const Tensor& self,
                                            const std::vector<int64_t>& output_size) {
    if (output_size.size() == 3) return output_size;
    return upsample_input_size3d(self);
}

const OpApi& upsample_nearest1d_v2_api() {
    static const OpApi api("aclnnUpsampleNearest1dV2");
    return api;
}

Tensor upsample_nearest1d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 std::optional<double> scales) {
    const OpApi& v2_api = upsample_nearest1d_v2_api();
    static const OpApi api("aclnnUpsampleNearest1d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 3 ||
        has_negative_stride(self) || (!v2_api.valid() && !api.valid())) {
        return cpu_fallback::Kernel<"upsample_nearest1d", sig::upsample_nearest1d>::call(
            self, output_size, scales);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size1d(self, output_size);
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], sizes[0]}, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCL);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCL);
    if (v2_api.valid()) {
        v2_api.run(index, ir, sr, static_cast<float>(scales.value_or(-1.0)), outr);
    } else {
        api.run(index, ir, sr, outr);
    }
    return out;
}

const OpApi& upsample_nearest1d_backward_api() {
    static const OpApi api("aclnnUpsampleNearest1dBackward");
    return api;
}

Tensor upsample_nearest1d_backward_kernel(const Tensor& grad_output,
                                          const std::vector<int64_t>& output_size,
                                          const std::vector<int64_t>& input_size,
                                          std::optional<double> scales) {
    const OpApi& api = upsample_nearest1d_backward_api();
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 3 || has_negative_stride(grad_output) || input_size.size() != 3 ||
        !api.valid()) {
        return cpu_fallback::Kernel<"upsample_nearest1d_backward",
                                    sig::upsample_nearest1d_backward>::call(
            grad_output, output_size, input_size, scales);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, osr, isr, scales.value_or(-1.0), dxr);
    return dx;
}

Tensor upsample_linear1d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                bool align_corners, std::optional<double> scales) {
    static const OpApi api("aclnnUpsampleLinear1d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 3 ||
        has_negative_stride(self) || !api.valid()) {
        return cpu_fallback::Kernel<"upsample_linear1d", sig::upsample_linear1d>::call(
            self, output_size, align_corners, scales);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size1d(self, output_size);
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], sizes[0]}, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor(self);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, ir, sr, align_corners, scales.value_or(0.0), outr);
    return out;
}

Tensor upsample_linear1d_backward_kernel(const Tensor& grad_output,
                                         const std::vector<int64_t>& output_size,
                                         const std::vector<int64_t>& input_size,
                                         bool align_corners, std::optional<double> scales) {
    static const OpApi api("aclnnUpsampleLinear1dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 3 || has_negative_stride(grad_output) || input_size.size() != 3 ||
        !api.valid()) {
        return cpu_fallback::Kernel<"upsample_linear1d_backward",
                                    sig::upsample_linear1d_backward>::call(
            grad_output, output_size, input_size, align_corners, scales);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, osr, isr, align_corners, scales.value_or(0.0), dxr);
    return dx;
}

Tensor upsample_nearest_exact1d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales) {
    static const OpApi api("aclnnUpsampleNearestExact1d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 3 ||
        has_negative_stride(self) || !api.valid()) {
        return cpu_fallback::Kernel<"_upsample_nearest_exact1d",
                                    sig::_upsample_nearest_exact1d>::call(self, output_size,
                                                                          scales);
    }
    if (output_size.size() == 1 && upsample_nearest1d_v2_api().valid() &&
        nearest_exact_matches_nearest(self.size(2), output_size[0], scales)) {
        return upsample_nearest1d_kernel(self, output_size, scales);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size1d(self, output_size);
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], sizes[0]}, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor(self);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, ir, sr, scales.value_or(0.0), outr);
    return out;
}

Tensor upsample_nearest_exact1d_backward_kernel(const Tensor& grad_output,
                                                const std::vector<int64_t>& output_size,
                                                const std::vector<int64_t>& input_size,
                                                std::optional<double> scales) {
    static const OpApi api("aclnnUpsampleNearestExact1dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 3 || has_negative_stride(grad_output) || input_size.size() != 3 ||
        !api.valid()) {
        return cpu_fallback::Kernel<"_upsample_nearest_exact1d_backward",
                                    sig::_upsample_nearest_exact1d_backward>::call(
            grad_output, output_size, input_size, scales);
    }
    if (output_size.size() == 1 && upsample_nearest1d_backward_api().valid() &&
        nearest_exact_matches_nearest(input_size[2], output_size[0], scales)) {
        return upsample_nearest1d_backward_kernel(grad_output, output_size, input_size, scales);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, osr, isr, scales.value_or(0.0), dxr);
    return dx;
}

Tensor upsample_nearest3d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 std::optional<double> scales_d, std::optional<double> scales_h,
                                 std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleNearest3d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 5 ||
        has_negative_stride(self) || !api.valid()) {
        return cpu_fallback::Kernel<"upsample_nearest3d", sig::upsample_nearest3d>::call(
            self, output_size, scales_d, scales_h, scales_w);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size3d(self, output_size);
    Tensor out = empty_on(
        {self.sizes()[0], self.sizes()[1], sizes[0], sizes[1], sizes[2]}, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCDHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCDHW);
    api.run(index, ir, sr, scales_d.value_or(0.0), scales_h.value_or(0.0),
            scales_w.value_or(0.0), outr);
    return out;
}

Tensor upsample_nearest3d_backward_kernel(const Tensor& grad_output,
                                          const std::vector<int64_t>& output_size,
                                          const std::vector<int64_t>& input_size,
                                          std::optional<double> scales_d,
                                          std::optional<double> scales_h,
                                          std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleNearest3dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 5 || has_negative_stride(grad_output) || input_size.size() != 5 ||
        !api.valid()) {
        return cpu_fallback::Kernel<"upsample_nearest3d_backward",
                                    sig::upsample_nearest3d_backward>::call(
            grad_output, output_size, input_size, scales_d, scales_h, scales_w);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCDHW);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCDHW);
    api.run(index, dyr, osr, isr, scales_d.value_or(0.0), scales_h.value_or(0.0),
            scales_w.value_or(0.0), dxr);
    return dx;
}

Tensor upsample_nearest_exact3d_kernel(const Tensor& self,
                                       const std::vector<int64_t>& output_size,
                                       std::optional<double> scales_d,
                                       std::optional<double> scales_h,
                                       std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleNearestExact3d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 5 ||
        has_negative_stride(self) || !api.valid()) {
        return cpu_fallback::Kernel<"_upsample_nearest_exact3d",
                                    sig::_upsample_nearest_exact3d>::call(
            self, output_size, scales_d, scales_h, scales_w);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size3d(self, output_size);
    Tensor out = empty_on(
        {self.sizes()[0], self.sizes()[1], sizes[0], sizes[1], sizes[2]}, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCDHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCDHW);
    api.run(index, ir, sr, scales_d.value_or(0.0), scales_h.value_or(0.0),
            scales_w.value_or(0.0), outr);
    return out;
}

Tensor upsample_nearest_exact3d_backward_kernel(const Tensor& grad_output,
                                                const std::vector<int64_t>& output_size,
                                                const std::vector<int64_t>& input_size,
                                                std::optional<double> scales_d,
                                                std::optional<double> scales_h,
                                                std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleNearestExact3dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 5 || has_negative_stride(grad_output) || input_size.size() != 5 ||
        !api.valid()) {
        return cpu_fallback::Kernel<"_upsample_nearest_exact3d_backward",
                                    sig::_upsample_nearest_exact3d_backward>::call(
            grad_output, output_size, input_size, scales_d, scales_h, scales_w);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCDHW);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCDHW);
    api.run(index, dyr, osr, isr, scales_d.value_or(0.0), scales_h.value_or(0.0),
            scales_w.value_or(0.0), dxr);
    return dx;
}

Tensor upsample_trilinear3d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                   bool align_corners, std::optional<double> scales_d,
                                   std::optional<double> scales_h,
                                   std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleTrilinear3d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 5 ||
        has_negative_stride(self) || !api.valid()) {
        return cpu_fallback::Kernel<"upsample_trilinear3d", sig::upsample_trilinear3d>::call(
            self, output_size, align_corners, scales_d, scales_h, scales_w);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size3d(self, output_size);
    Tensor out = empty_on(
        {self.sizes()[0], self.sizes()[1], sizes[0], sizes[1], sizes[2]}, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCDHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCDHW);
    api.run(index, ir, sr, align_corners, scales_d.value_or(0.0), scales_h.value_or(0.0),
            scales_w.value_or(0.0), outr);
    return out;
}

Tensor upsample_trilinear3d_backward_kernel(const Tensor& grad_output,
                                            const std::vector<int64_t>& output_size,
                                            const std::vector<int64_t>& input_size,
                                            bool align_corners, std::optional<double> scales_d,
                                            std::optional<double> scales_h,
                                            std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleTrilinear3dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 5 || has_negative_stride(grad_output) || input_size.size() != 5 ||
        !api.valid()) {
        return cpu_fallback::Kernel<"upsample_trilinear3d_backward",
                                    sig::upsample_trilinear3d_backward>::call(
            grad_output, output_size, input_size, align_corners, scales_d, scales_h, scales_w);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCDHW);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCDHW);
    api.run(index, dyr, osr, isr, align_corners, scales_d.value_or(0.0), scales_h.value_or(0.0),
            scales_w.value_or(0.0), dxr);
    return dx;
}

Tensor upsample_bicubic2d_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                                 bool align_corners, std::optional<double> scales_h,
                                 std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleBicubic2d");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || self.dim() != 4 ||
        has_negative_stride(self) || output_size.size() != 2 || !api.valid()) {
        return cpu_fallback::Kernel<"upsample_bicubic2d", sig::upsample_bicubic2d>::call(
            self, output_size, align_corners, scales_h, scales_w);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> sizes = upsample_output_size(self, output_size);
    Tensor out = empty_on({self.sizes()[0], self.sizes()[1], sizes[0], sizes[1]}, self.dtype(),
                          index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(self, ACL_FORMAT_NCHW);
    const AclIntArrayRef sr = args.ints(sizes);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    api.run(index, ir, sr, align_corners, scales_h.value_or(0.0), scales_w.value_or(0.0), outr);
    return out;
}

Tensor upsample_bicubic2d_backward_kernel(const Tensor& grad_output,
                                          const std::vector<int64_t>& output_size,
                                          const std::vector<int64_t>& input_size,
                                          bool align_corners, std::optional<double> scales_h,
                                          std::optional<double> scales_w) {
    static const OpApi api("aclnnUpsampleBicubic2dBackward");
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        grad_output.dim() != 4 || has_negative_stride(grad_output) || input_size.size() != 4 ||
        output_size.size() != 2 || !api.valid()) {
        return cpu_fallback::Kernel<"upsample_bicubic2d_backward",
                                    sig::upsample_bicubic2d_backward>::call(
            grad_output, output_size, input_size, align_corners, scales_h, scales_w);
    }
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    Tensor dx = empty_on(input_size, grad_output.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor_format(dy, ACL_FORMAT_NCHW);
    const AclIntArrayRef osr = args.ints(output_size);
    const AclIntArrayRef isr = args.ints(input_size);
    const AclTensorRef dxr = args.tensor_format(dx, ACL_FORMAT_NCHW);
    api.run(index, dyr, osr, isr, align_corners, scales_h.value_or(0.0), scales_w.value_or(0.0),
            dxr);
    return dx;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUConvPoolKernels) {
    m.impl("conv1d", static_cast<sig::conv1d*>(&conv1d_kernel));
    m.impl("convolution", static_cast<sig::convolution*>(&convolution_kernel));
    m.impl("convolution_overrideable",
           static_cast<sig::convolution_overrideable*>(&convolution_overrideable_kernel));
    m.impl("conv_transpose1d", static_cast<sig::conv_transpose1d*>(&conv_transpose1d_kernel));
    m.impl("conv_transpose2d", static_cast<sig::conv_transpose2d*>(&conv_transpose2d_kernel));
    m.impl("conv_transpose3d", static_cast<sig::conv_transpose3d*>(&conv_transpose3d_kernel));
    m.impl("conv2d", static_cast<sig::conv2d*>(&conv2d_kernel));
    m.impl("conv2d_relu", static_cast<sig::conv2d_relu*>(&conv2d_relu_kernel));
    m.impl("deform_conv2d", static_cast<sig::deform_conv2d*>(&deform_conv2d_kernel));
    m.impl("deform_conv2d_backward",
           static_cast<sig::deform_conv2d_backward*>(&deform_conv2d_backward_kernel));
    m.impl("_conv_depthwise2d", static_cast<sig::_conv_depthwise2d*>(&conv_depthwise2d_kernel));
    m.impl("conv_depthwise3d", static_cast<sig::conv_depthwise3d*>(&conv_depthwise3d_kernel));
    m.impl("convolution_backward",
           static_cast<sig::convolution_backward*>(&convolution_backward_kernel));
    m.impl("convolution_backward_overrideable",
           static_cast<sig::convolution_backward_overrideable*>(
               &convolution_backward_overrideable_kernel));
    m.impl("conv1d_grad_input", static_cast<sig::conv1d_grad_input*>(&conv1d_grad_input_kernel));
    m.impl("conv1d_grad_weight", static_cast<sig::conv1d_grad_weight*>(&conv1d_grad_weight_kernel));
    m.impl("conv1d_grad_bias", static_cast<sig::conv1d_grad_bias*>(&conv1d_grad_bias_kernel));
    m.impl("conv2d_grad_input", static_cast<sig::conv2d_grad_input*>(&conv2d_grad_input_kernel));
    m.impl("conv2d_grad_weight", static_cast<sig::conv2d_grad_weight*>(&conv2d_grad_weight_kernel));
    m.impl("conv2d_grad_bias", static_cast<sig::conv2d_grad_bias*>(&conv2d_grad_bias_kernel));
    m.impl("conv3d_grad_input", static_cast<sig::conv3d_grad_input*>(&conv3d_grad_input_kernel));
    m.impl("conv3d_grad_weight", static_cast<sig::conv3d_grad_weight*>(&conv3d_grad_weight_kernel));
    m.impl("conv3d_grad_bias", static_cast<sig::conv3d_grad_bias*>(&conv3d_grad_bias_kernel));
    m.impl("conv_transpose1d_grad_input",
           static_cast<sig::conv_transpose1d_grad_input*>(&conv_transpose1d_grad_input_kernel));
    m.impl("conv_transpose1d_grad_weight",
           static_cast<sig::conv_transpose1d_grad_weight*>(&conv_transpose1d_grad_weight_kernel));
    m.impl("conv_transpose1d_grad_bias",
           static_cast<sig::conv_transpose1d_grad_bias*>(&conv_transpose1d_grad_bias_kernel));
    m.impl("conv_transpose2d_grad_input",
           static_cast<sig::conv_transpose2d_grad_input*>(&conv_transpose2d_grad_input_kernel));
    m.impl("conv_transpose2d_grad_weight",
           static_cast<sig::conv_transpose2d_grad_weight*>(&conv_transpose2d_grad_weight_kernel));
    m.impl("conv_transpose2d_grad_bias",
           static_cast<sig::conv_transpose2d_grad_bias*>(&conv_transpose2d_grad_bias_kernel));
    m.impl("conv_transpose3d_grad_input",
           static_cast<sig::conv_transpose3d_grad_input*>(&conv_transpose3d_grad_input_kernel));
    m.impl("conv_transpose3d_grad_weight",
           static_cast<sig::conv_transpose3d_grad_weight*>(&conv_transpose3d_grad_weight_kernel));
    m.impl("conv_transpose3d_grad_bias",
           static_cast<sig::conv_transpose3d_grad_bias*>(&conv_transpose3d_grad_bias_kernel));
    m.impl("conv3d", static_cast<sig::conv3d*>(&conv3d_kernel));
    m.impl("max_pool2d", static_cast<sig::max_pool2d*>(&max_pool2d_kernel));
    m.impl("max_pool2d_with_indices",
           static_cast<sig::max_pool2d_with_indices*>(&max_pool2d_indices_kernel));
    m.impl("max_pool2d_backward", static_cast<sig::max_pool2d_backward*>(&max_pool2d_backward_kernel));
    m.impl("max_pool2d_with_indices_backward",
           static_cast<sig::max_pool2d_with_indices_backward*>(
               &max_pool2d_with_indices_backward_kernel));
    m.impl("avg_pool2d", static_cast<sig::avg_pool2d*>(&avg_pool2d_kernel));
    m.impl("avg_pool2d_backward",
           static_cast<sig::avg_pool2d_backward*>(&avg_pool2d_backward_kernel));
    m.impl("avg_pool3d", static_cast<sig::avg_pool3d*>(&avg_pool3d_kernel));
    m.impl("avg_pool3d_backward",
           static_cast<sig::avg_pool3d_backward*>(&avg_pool3d_backward_kernel));
    m.impl("max_pool3d", static_cast<sig::max_pool3d*>(&max_pool3d_kernel));
    m.impl("max_pool3d_with_indices",
           static_cast<sig::max_pool3d_with_indices*>(&max_pool3d_indices_kernel));
    m.impl("max_pool3d_with_indices_backward",
           static_cast<sig::max_pool3d_with_indices_backward*>(
               &max_pool3d_with_indices_backward_kernel));
    m.impl("max_pool3d_backward",
           static_cast<sig::max_pool3d_backward*>(&max_pool3d_backward_kernel));
    m.impl("avg_pool1d", static_cast<sig::avg_pool1d*>(&avg_pool1d_kernel));
    m.impl("max_pool1d", static_cast<sig::max_pool1d*>(&max_pool1d_kernel));
    m.impl("max_pool1d_with_indices",
           static_cast<sig::max_pool1d_with_indices*>(&max_pool1d_indices_kernel));
    m.impl("max_unpool2d", static_cast<sig::max_unpool2d*>(&max_unpool2d_kernel));
    m.impl("max_unpool2d_backward",
           static_cast<sig::max_unpool2d_backward*>(&max_unpool2d_backward_kernel));
    m.impl("max_unpool3d", static_cast<sig::max_unpool3d*>(&max_unpool3d_kernel));
    m.impl("max_unpool3d_backward",
           static_cast<sig::max_unpool3d_backward*>(&max_unpool3d_backward_kernel));
    m.impl("adaptive_avg_pool2d",
           static_cast<sig::adaptive_avg_pool2d*>(&adaptive_avg_pool2d_kernel));
    m.impl("adaptive_avg_pool1d",
           static_cast<sig::adaptive_avg_pool1d*>(&adaptive_avg_pool1d_kernel));
    m.impl("adaptive_avg_pool2d_backward",
           static_cast<sig::adaptive_avg_pool2d_backward*>(&adaptive_avg_pool2d_backward_kernel));
    m.impl("adaptive_max_pool2d",
           static_cast<sig::adaptive_max_pool2d*>(&adaptive_max_pool2d_kernel));
    m.impl("adaptive_max_pool2d_with_indices",
           static_cast<sig::adaptive_max_pool2d_with_indices*>(
               &adaptive_max_pool2d_indices_kernel));
    m.impl("adaptive_max_pool2d_backward",
           static_cast<sig::adaptive_max_pool2d_backward*>(
               &adaptive_max_pool2d_backward_kernel));
    m.impl("adaptive_max_pool2d_with_indices_backward",
           static_cast<sig::adaptive_max_pool2d_with_indices_backward*>(
               &adaptive_max_pool2d_with_indices_backward_kernel));
    m.impl("adaptive_max_pool1d",
           static_cast<sig::adaptive_max_pool1d*>(&adaptive_max_pool1d_kernel));
    m.impl("adaptive_max_pool3d",
           static_cast<sig::adaptive_max_pool3d*>(&adaptive_max_pool3d_kernel));
    m.impl("adaptive_max_pool3d_backward",
           static_cast<sig::adaptive_max_pool3d_backward*>(
               &adaptive_max_pool3d_backward_kernel));
    m.impl("upsample_nearest2d",
           static_cast<sig::upsample_nearest2d*>(&upsample_nearest2d_kernel));
    m.impl("upsample_nearest2d_backward",
           static_cast<sig::upsample_nearest2d_backward*>(&upsample_nearest2d_backward_kernel));
    m.impl("upsample_bilinear2d",
           static_cast<sig::upsample_bilinear2d*>(&upsample_bilinear2d_kernel));
    m.impl("upsample_bilinear2d_backward",
           static_cast<sig::upsample_bilinear2d_backward*>(&upsample_bilinear2d_backward_kernel));
    m.impl("_upsample_nearest_exact2d",
           static_cast<sig::_upsample_nearest_exact2d*>(&upsample_nearest_exact2d_kernel));
    m.impl("upsample_nearest1d", static_cast<sig::upsample_nearest1d*>(&upsample_nearest1d_kernel));
    m.impl("upsample_nearest1d_backward",
           static_cast<sig::upsample_nearest1d_backward*>(&upsample_nearest1d_backward_kernel));
    m.impl("upsample_linear1d", static_cast<sig::upsample_linear1d*>(&upsample_linear1d_kernel));
    m.impl("upsample_linear1d_backward",
           static_cast<sig::upsample_linear1d_backward*>(&upsample_linear1d_backward_kernel));
    m.impl("_upsample_nearest_exact1d",
           static_cast<sig::_upsample_nearest_exact1d*>(&upsample_nearest_exact1d_kernel));
    m.impl("_upsample_nearest_exact1d_backward",
           static_cast<sig::_upsample_nearest_exact1d_backward*>(
               &upsample_nearest_exact1d_backward_kernel));
    m.impl("upsample_nearest3d", static_cast<sig::upsample_nearest3d*>(&upsample_nearest3d_kernel));
    m.impl("upsample_nearest3d_backward",
           static_cast<sig::upsample_nearest3d_backward*>(&upsample_nearest3d_backward_kernel));
    m.impl("_upsample_nearest_exact3d",
           static_cast<sig::_upsample_nearest_exact3d*>(&upsample_nearest_exact3d_kernel));
    m.impl("_upsample_nearest_exact3d_backward",
           static_cast<sig::_upsample_nearest_exact3d_backward*>(
               &upsample_nearest_exact3d_backward_kernel));
    m.impl("upsample_trilinear3d",
           static_cast<sig::upsample_trilinear3d*>(&upsample_trilinear3d_kernel));
    m.impl("upsample_trilinear3d_backward",
           static_cast<sig::upsample_trilinear3d_backward*>(&upsample_trilinear3d_backward_kernel));
    m.impl("upsample_bicubic2d",
           static_cast<sig::upsample_bicubic2d*>(&upsample_bicubic2d_kernel));
    m.impl("upsample_bicubic2d_backward",
           static_cast<sig::upsample_bicubic2d_backward*>(&upsample_bicubic2d_backward_kernel));
    m.impl("_upsample_nearest_exact2d_backward",
           static_cast<sig::_upsample_nearest_exact2d_backward*>(
               &upsample_nearest_exact2d_backward_kernel));
    m.impl("embedding", static_cast<sig::embedding*>(&embedding_kernel));
    m.impl("embedding_dense_backward",
           static_cast<sig::embedding_dense_backward*>(&embedding_dense_backward_kernel));
    m.impl("embedding_backward",
           static_cast<sig::embedding_backward*>(&embedding_backward_kernel));
    m.impl("grid_sampler_2d", static_cast<sig::grid_sampler_2d*>(&grid_sampler_2d_kernel));
    m.impl("grid_sampler_2d_backward",
           static_cast<sig::grid_sampler_2d_backward*>(&grid_sampler_2d_backward_kernel));
    m.impl("grid_sampler_3d", static_cast<sig::grid_sampler_3d*>(&grid_sampler_3d_kernel));
    m.impl("grid_sampler_3d_backward",
           static_cast<sig::grid_sampler_3d_backward*>(&grid_sampler_3d_backward_kernel));
    m.impl("_adaptive_avg_pool2d",
           static_cast<sig::_adaptive_avg_pool2d*>(&adaptive_avg_pool2d_kernel));
    m.impl("_adaptive_avg_pool2d_backward",
           static_cast<sig::_adaptive_avg_pool2d_backward*>(
               &adaptive_avg_pool2d_backward_kernel));
    m.impl("adaptive_avg_pool3d",
           static_cast<sig::adaptive_avg_pool3d*>(&adaptive_avg_pool3d_op_kernel));
    m.impl("adaptive_avg_pool3d_backward",
           static_cast<sig::adaptive_avg_pool3d_backward*>(
               &adaptive_avg_pool3d_backward_op_kernel));
    m.impl("_adaptive_avg_pool3d",
           static_cast<sig::_adaptive_avg_pool3d*>(&adaptive_avg_pool3d_kernel));
    m.impl("_adaptive_avg_pool3d_backward",
           static_cast<sig::_adaptive_avg_pool3d_backward*>(
               &adaptive_avg_pool3d_backward_kernel));
}

} // namespace npu
} // namespace tensorplay
