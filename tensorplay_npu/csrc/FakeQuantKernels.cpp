// Pseudo-quantization that keeps the storage type, forward and the mask it
// hands the backward pass.  The affine shift-and-round is one operator launch;
// the backward pass is a mask multiply.

#include <optional>
#include <tuple>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "DType.h"
#include "Quantizer.h"
#include "Scalar.h"
#include "TpxOps.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace ops = tensorplay::tpx::ops;

namespace {

namespace sig = kernel_signatures;

// The pseudo-quantization operator reads only FLOAT16/FLOAT32 operands.
bool fake_quant_operand(const Tensor& t) {
    return t.device().is_privateuse1() &&
           (t.dtype() == DType::Float16 || t.dtype() == DType::Float32) &&
           t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

Tensor scalar_on_device(const Scalar& value, DType dtype, int index) {
    Tensor t = empty_on({1}, dtype, index);
    t.fill_(value);
    return t;
}

// One FLOAT16/FLOAT32 launch of the pseudo-quantization operator.  ``mask``
// is always produced; the callers that only return the values drop it.
std::tuple<Tensor, Tensor> fake_quant_launch(const Tensor& self, const Tensor& scale,
                                             const Tensor& zero_point, float enabled,
                                             std::optional<int64_t> axis,
                                             int64_t quant_min, int64_t quant_max) {
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    Tensor mask = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return {out, mask};
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef sc = args.tensor(scale);
    const AclTensorRef zpr = args.tensor(zero_point);
    const AclTensorRef outr = args.tensor(out);
    const AclTensorRef maskr = args.tensor(mask);
    if (axis) {
        static const OpApi api("aclnnFakeQuantPerChannelAffineCachemask");
        api.run(index, selfr, sc, zpr, *axis, quant_min, quant_max, outr, maskr);
    } else {
        static const OpApi api("aclnnFakeQuantPerTensorAffineCachemask");
        api.run(index, selfr, sc, zpr, enabled, quant_min, quant_max, outr, maskr);
    }
    return {out, mask};
}

// A 1-D device scale for the per-channel operator, honouring the supported
// element types.
Tensor channel_scale(const Tensor& scale, const Tensor& self) {
    Tensor sc = scale.to(self.device());
    if (isIntegralType(sc.dtype()) || sc.dtype() == DType::Float64) {
        sc = sc.to(DType::Float32);
    }
    return sc;
}

Tensor channel_zero_point(const Tensor& zero_point, const Tensor& self) {
    Tensor zp = zero_point.to(self.device());
    if (isIntegralType(zp.dtype())) return zp.to(DType::Int32);
    if (zp.dtype() == DType::Float64) return zp.to(DType::Float32);
    return zp;
}

// -- wrappers that only return the pseudo-quantized values -----------------

Tensor fake_quantize_per_tensor_affine_kernel(const Tensor& self, double scale,
                                              int64_t zero_point, int64_t quant_min,
                                              int64_t quant_max) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fake_quantize_per_tensor_affine",
                                    sig::fake_quantize_per_tensor_affine>::call(
            self, scale, zero_point, quant_min, quant_max);
    };
    if (!fake_quant_operand(self) || quant_min > quant_max) return host();
    const int index = index_of(self.device());
    Tensor sc = scalar_on_device(Scalar(scale), DType::Float32, index);
    Tensor zp = scalar_on_device(Scalar(zero_point), DType::Int32, index);
    return std::get<0>(
        fake_quant_launch(self, sc, zp, 1.0f, std::nullopt, quant_min, quant_max));
}

Tensor fake_quantize_per_tensor_affine_tensor_qparams_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point, int64_t quant_min,
    int64_t quant_max) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fake_quantize_per_tensor_affine.tensor_qparams",
                                    sig::fake_quantize_per_tensor_affine__tensor_qparams>::
            call(self, scale, zero_point, quant_min, quant_max);
    };
    if (!fake_quant_operand(self) || scale.numel() != 1 || zero_point.numel() != 1 ||
        quant_min > quant_max) {
        return host();
    }
    Tensor sc = channel_scale(scale, self);
    Tensor zp = channel_zero_point(zero_point, self);
    return std::get<0>(
        fake_quant_launch(self, sc, zp, 1.0f, std::nullopt, quant_min, quant_max));
}

Tensor fake_quantize_per_channel_affine_kernel(const Tensor& self, const Tensor& scale,
                                               const Tensor& zero_point, int64_t axis,
                                               int64_t quant_min, int64_t quant_max) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fake_quantize_per_channel_affine",
                                    sig::fake_quantize_per_channel_affine>::call(
            self, scale, zero_point, axis, quant_min, quant_max);
    };
    if (!fake_quant_operand(self) || scale.dim() != 1 || zero_point.dim() != 1 ||
        scale.numel() != zero_point.numel() || quant_min > quant_max) {
        return host();
    }
    int64_t ax = axis < 0 ? axis + self.dim() : axis;
    if (ax < 0 || ax >= self.dim() || scale.numel() != self.size(ax)) return host();
    Tensor sc = channel_scale(scale, self);
    Tensor zp = channel_zero_point(zero_point, self);
    return std::get<0>(fake_quant_launch(self, sc, zp, 1.0f, ax, quant_min, quant_max));
}

// -- cache-mask variants ----------------------------------------------------

std::tuple<Tensor, Tensor> fake_quantize_per_tensor_affine_cachemask_kernel(
    const Tensor& self, double scale, int64_t zero_point, int64_t quant_min,
    int64_t quant_max) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fake_quantize_per_tensor_affine_cachemask",
                                    sig::fake_quantize_per_tensor_affine_cachemask>::call(
            self, scale, zero_point, quant_min, quant_max);
    };
    if (!fake_quant_operand(self) || quant_min > quant_max) return host();
    const int index = index_of(self.device());
    Tensor sc = scalar_on_device(Scalar(scale), DType::Float32, index);
    Tensor zp = scalar_on_device(Scalar(zero_point), DType::Int32, index);
    return fake_quant_launch(self, sc, zp, 1.0f, std::nullopt, quant_min, quant_max);
}

std::tuple<Tensor, Tensor> fake_quantize_per_tensor_affine_cachemask_tensor_qparams_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point,
    const Tensor& fake_quant_enabled, int64_t quant_min, int64_t quant_max) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
                                    sig::_fake_quantize_per_tensor_affine_cachemask_tensor_qparams>::
            call(self, scale, zero_point, fake_quant_enabled, quant_min, quant_max);
    };
    if (!fake_quant_operand(self) || scale.numel() != 1 || zero_point.numel() != 1 ||
        quant_min > quant_max) {
        return host();
    }
    const float enabled = static_cast<float>(
        fake_quant_enabled.to(Device(DeviceType::CPU)).item().toDouble());
    Tensor sc = channel_scale(scale, self);
    Tensor zp = channel_zero_point(zero_point, self);
    return fake_quant_launch(self, sc, zp, enabled, std::nullopt, quant_min, quant_max);
}

std::tuple<Tensor, Tensor> fake_quantize_per_channel_affine_cachemask_kernel(
    const Tensor& self, const Tensor& scale, const Tensor& zero_point, int64_t axis,
    int64_t quant_min, int64_t quant_max) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fake_quantize_per_channel_affine_cachemask",
                                    sig::fake_quantize_per_channel_affine_cachemask>::call(
            self, scale, zero_point, axis, quant_min, quant_max);
    };
    if (!fake_quant_operand(self) || scale.dim() != 1 || zero_point.dim() != 1 ||
        scale.numel() != zero_point.numel() || quant_min > quant_max) {
        return host();
    }
    int64_t ax = axis < 0 ? axis + self.dim() : axis;
    if (ax < 0 || ax >= self.dim() || scale.numel() != self.size(ax)) return host();
    Tensor sc = channel_scale(scale, self);
    Tensor zp = channel_zero_point(zero_point, self);
    return fake_quant_launch(self, sc, zp, 1.0f, ax, quant_min, quant_max);
}

// -- backward: the gradient passes where the mask is set --------------------

Tensor fake_quantize_cachemask_backward_kernel(const Tensor& grad, const Tensor& mask) {
    if (!fake_quant_operand(grad) || !mask.device().is_privateuse1() ||
        mask.dtype() != DType::Bool) {
        return cpu_fallback::Kernel<"fake_quantize_per_tensor_affine_cachemask_backward",
                                    sig::fake_quantize_per_tensor_affine_cachemask_backward>::
            call(grad, mask);
    }
    if (grad.numel() == 0) return grad;
    return ops::mul(grad, cast_on_device(mask, grad.dtype()));
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUFakeQuantKernels) {
    m.impl("fake_quantize_per_tensor_affine",
           static_cast<sig::fake_quantize_per_tensor_affine*>(
               &fake_quantize_per_tensor_affine_kernel));
    m.impl("fake_quantize_per_tensor_affine.tensor_qparams",
           static_cast<sig::fake_quantize_per_tensor_affine__tensor_qparams*>(
               &fake_quantize_per_tensor_affine_tensor_qparams_kernel));
    m.impl("fake_quantize_per_tensor_affine_cachemask",
           static_cast<sig::fake_quantize_per_tensor_affine_cachemask*>(
               &fake_quantize_per_tensor_affine_cachemask_kernel));
    m.impl("_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
           static_cast<sig::_fake_quantize_per_tensor_affine_cachemask_tensor_qparams*>(
               &fake_quantize_per_tensor_affine_cachemask_tensor_qparams_kernel));
    m.impl("fake_quantize_per_tensor_affine_cachemask_backward",
           static_cast<sig::fake_quantize_per_tensor_affine_cachemask_backward*>(
               &fake_quantize_cachemask_backward_kernel));
    m.impl("fake_quantize_per_channel_affine",
           static_cast<sig::fake_quantize_per_channel_affine*>(
               &fake_quantize_per_channel_affine_kernel));
    m.impl("fake_quantize_per_channel_affine_cachemask",
           static_cast<sig::fake_quantize_per_channel_affine_cachemask*>(
               &fake_quantize_per_channel_affine_cachemask_kernel));
    m.impl("fake_quantize_per_channel_affine_cachemask_backward",
           static_cast<sig::fake_quantize_per_channel_affine_cachemask_backward*>(
               &fake_quantize_cachemask_backward_kernel));
}

}  // namespace npu
}  // namespace tensorplay