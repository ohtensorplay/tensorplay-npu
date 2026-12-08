// Quantization through the Ascend operator library.

#include <optional>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "Quantizer.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

// -- quantize per tensor ---------------------------------------------------

const OpApi& quantize_api() {
    static const OpApi api("aclnnQuantize");
    return api;
}

// A small constant tensor on the device, carrying the per-tensor scale and
// zero point that the operator reads as 1-D tensors.
Tensor scalar_on_device(const Scalar& value, DType dtype, int index) {
    Tensor t = empty_on({1}, dtype, index);
    t.fill_(value);
    return t;
}

Tensor quantize_per_tensor_kernel(const Tensor& self, double scale, int64_t zero_point,
                                  DType dtype) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantize_per_tensor", sig::quantize_per_tensor>::call(
            self, scale, zero_point, dtype);
    };
    aclDataType data_type = ACL_DT_UNDEFINED;
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        has_negative_stride(self) || !quantize_api().valid() ||
        !acl_dtype_of(dtype, &data_type)) {
        return host();
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> out_shape(self.sizes().begin(), self.sizes().end());
    Tensor out = empty_on(out_shape, dtype, index);
    out.unsafeGetTensorImpl()->set_quantizer(
        make_per_tensor_affine_quantizer(scale, zero_point, dtype));
    if (out.numel() == 0) return out;
    Tensor scales = scalar_on_device(Scalar(scale), DType::Float32, index);
    Tensor zero_points = scalar_on_device(Scalar(zero_point), DType::Int32, index);
    AclArgs args;
    const AclTensorRef sr = args.tensor_format(self, ACL_FORMAT_ND);
    const AclTensorRef scr = args.tensor_format(scales, ACL_FORMAT_ND);
    const AclTensorRef zpr = args.tensor_format(zero_points, ACL_FORMAT_ND);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_ND);
    quantize_api().run(index, sr, scr, zpr, data_type, static_cast<int64_t>(1), outr);
    return out;
}

// -- quantize per channel ---------------------------------------------------

Tensor quantize_per_channel_kernel(const Tensor& self, const Tensor& scales,
                                   const Tensor& zero_points, int64_t axis, DType dtype) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantize_per_channel", sig::quantize_per_channel>::call(
            self, scales, zero_points, axis, dtype);
    };
    aclDataType data_type = ACL_DT_UNDEFINED;
    if (!self.device().is_privateuse1() || !scales.device().is_privateuse1() ||
        !zero_points.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        has_negative_stride(self) || has_negative_stride(scales) ||
        has_negative_stride(zero_points) || !quantize_api().valid() ||
        !acl_dtype_of(dtype, &data_type)) {
        return host();
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> out_shape(self.sizes().begin(), self.sizes().end());
    Tensor out = empty_on(out_shape, dtype, index);
    out.unsafeGetTensorImpl()->set_quantizer(
        make_per_channel_affine_quantizer(scales, zero_points, axis, dtype));
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor_format(self, ACL_FORMAT_ND);
    const AclTensorRef scr = args.tensor_format(scales, ACL_FORMAT_ND);
    const AclTensorRef zpr = args.tensor_format(zero_points, ACL_FORMAT_ND);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_ND);
    quantize_api().run(index, sr, scr, zpr, data_type, axis, outr);
    return out;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUQuantizeKernels) {
    m.impl("quantize_per_tensor",
           static_cast<sig::quantize_per_tensor*>(&quantize_per_tensor_kernel));
    m.impl("quantize_per_channel",
           static_cast<sig::quantize_per_channel*>(&quantize_per_channel_kernel));
}

}  // namespace npu
}  // namespace tensorplay