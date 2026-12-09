// Quantizer metadata and the quantized allocation / conversion entries on the
// Ascend device.
//
// The scale, zero point and scheme entries only inspect the quantizer a tensor
// already carries, so they do no device work.  The conversion entries read the
// integer codes as floats and place them on the real line with the same
// shift-and-scale composition the quantized operator family uses.

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "DType.h"
#include "QuantParams.h"
#include "Quantizer.h"
#include "TpxOps.h"
#include "tensorplay/ops/KernelSignatures.h"
#include "tensorplay/ops/TensorRedispatchGenerated.h"

namespace tensorplay {
namespace npu {

namespace ops = tensorplay::tpx::ops;

namespace {

namespace sig = kernel_signatures;

bool on_device(const Tensor& t) { return t.device().is_privateuse1(); }

Tensor real_from_codes(const Tensor& q, double scale, int64_t zero_point) {
    Tensor f = q.to(DType::Float32);
    if (zero_point != 0) {
        f = ops::sub(f, Scalar(zero_point), Scalar(static_cast<int64_t>(1)));
    }
    if (scale != 1.0) f = ops::mul(f, Scalar(scale));
    return f;
}

// A per-channel parameter vector broadcasts along the axis it describes.
Tensor real_from_codes_axis(const Tensor& q, const Tensor& scales,
                            const Tensor& zero_points, int64_t axis) {
    Tensor f = q.to(DType::Float32);
    Tensor sc = scales.to(q.device()).to(DType::Float32);
    Tensor zp = zero_points.to(q.device()).to(DType::Float32);
    if (sc.numel() == 1) {
        return real_from_codes(q, sc.item().toDouble(),
                               static_cast<int64_t>(std::llround(zp.item().toDouble())));
    }
    std::vector<int64_t> shape(f.dim(), 1);
    shape[axis] = sc.numel();
    return ops::mul(ops::sub(f, zp.reshape(shape), Scalar(static_cast<int64_t>(1))),
                    sc.reshape(shape));
}

// -- quantizer metadata ----------------------------------------------------

double q_scale_kernel(const Tensor& self) { return quantized::q_scale(self); }

int64_t q_zero_point_kernel(const Tensor& self) { return quantized::q_zero_point(self); }

Tensor q_per_channel_scales_kernel(const Tensor& self) {
    return quantized::q_per_channel_scales(self);
}

Tensor q_per_channel_zero_points_kernel(const Tensor& self) {
    return quantized::q_per_channel_zero_points(self);
}

int64_t q_per_channel_axis_kernel(const Tensor& self) {
    return quantized::q_per_channel_axis(self);
}

int64_t qscheme_kernel(const Tensor& self) {
    quantized::require_quantized(self, "qscheme");
    return static_cast<int64_t>(quantized::quantizer_of(self)->qscheme());
}

// -- integer view and dequantization --------------------------------------

Tensor int_repr_kernel(const Tensor& self) {
    quantized::require_quantized(self, "int_repr");
    if (subByteElementPerByte(self.dtype()) > 1) {
        const int64_t pack = subByteElementPerByte(self.dtype());
        const int64_t count = (self.numel() + pack - 1) / pack;
        Tensor bytes(self.impl()->storage(), {count}, {1}, DType::UInt8,
                     self.storage_offset());
        return bytes.clone();
    }
    return quantized::strip_quantizer(self).clone();
}

Tensor dequantize_self_kernel(const Tensor& self) {
    auto host = [&] {
        return cpu_fallback::Kernel<"dequantize.self", sig::dequantize__self>::call(self);
    };
    if (!on_device(self)) return host();
    if (!quantized::is_quantized(self)) return self.to(DType::Float32);
    if (subByteElementPerByte(self.dtype()) > 1) return host();
    const auto q = quantized::quantizer_of(self);
    const QScheme scheme = q->qscheme();
    if (isPerTensorQScheme(scheme)) {
        return real_from_codes(self, q->scale(), q->zero_point());
    }
    if (isPerChannelQScheme(scheme)) {
        return real_from_codes_axis(self, q->scales(), q->zero_points(), q->axis());
    }
    return host();
}

// -- quantized allocation and code attachment -----------------------------

// Quantized dtype that backs a raw integer code tensor.
DType quantized_dtype_for(const Tensor& codes, const char* op) {
    switch (codes.dtype()) {
        case DType::Int8: return DType::QInt8;
        case DType::UInt8: return DType::QUInt8;
        case DType::Int32: return DType::QInt32;
        default:
            TP_THROW(TypeError, std::string(op) +
                                    ": codes must be Int8, UInt8 or Int32, got " +
                                    toString(codes.dtype()));
    }
}

Tensor empty_affine_quantized_kernel(const std::vector<int64_t>& size,
                                     std::optional<DType> dtype, std::optional<int64_t> layout,
                                     std::optional<Device> device,
                                     std::optional<bool> pin_memory, double scale,
                                     int64_t zero_point,
                                     std::optional<int64_t> memory_format) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_empty_affine_quantized",
                                    sig::_empty_affine_quantized>::call(
            size, dtype, layout, device, pin_memory, scale, zero_point, memory_format);
    };
    (void)layout;
    (void)memory_format;
    if (!device || !device->is_privateuse1() || pin_memory.value_or(false)) return host();
    const DType dt = dtype.value_or(DType::QInt8);
    if (!isQuantizedType(dt)) return host();
    Tensor out = empty_on(size, dt, index_of(*device));
    out.unsafeGetTensorImpl()->set_quantizer(
        make_per_tensor_affine_quantizer(scale, zero_point, dt));
    return out;
}

Tensor empty_per_channel_affine_quantized_kernel(
    const std::vector<int64_t>& size, const Tensor& scales, const Tensor& zero_points,
    int64_t axis, std::optional<DType> dtype, std::optional<int64_t> layout,
    std::optional<Device> device, std::optional<bool> pin_memory,
    std::optional<int64_t> memory_format) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_empty_per_channel_affine_quantized",
                                    sig::_empty_per_channel_affine_quantized>::call(
            size, scales, zero_points, axis, dtype, layout, device, pin_memory,
            memory_format);
    };
    (void)layout;
    (void)memory_format;
    if (!device || !device->is_privateuse1() || pin_memory.value_or(false)) return host();
    const DType dt = dtype.value_or(DType::QInt8);
    if (!isQuantizedType(dt)) return host();
    if (axis < 0) axis += static_cast<int64_t>(size.size());
    if (axis < 0 || axis >= static_cast<int64_t>(size.size())) return host();
    if (scales.dim() != 1 || zero_points.shape() != scales.shape() ||
        scales.size(0) != size[axis]) {
        return host();
    }
    Tensor out = empty_on(size, dt, index_of(*device));
    out.unsafeGetTensorImpl()->set_quantizer(
        make_per_channel_affine_quantizer(scales, zero_points, axis, dt));
    return out;
}

Tensor make_per_tensor_quantized_tensor_kernel(const Tensor& self, double scale,
                                               int64_t zero_point) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_make_per_tensor_quantized_tensor",
                                    sig::_make_per_tensor_quantized_tensor>::call(
            self, scale, zero_point);
    };
    if (!on_device(self) || !(scale > 0.0)) return host();
    const DType qdt = quantized_dtype_for(self, "_make_per_tensor_quantized_tensor");
    return quantized::make_qtensor(
        self.clone(), make_per_tensor_affine_quantizer(scale, zero_point, qdt), qdt);
}

Tensor make_per_channel_quantized_tensor_kernel(const Tensor& self, const Tensor& scale,
                                                const Tensor& zero_point, int64_t axis) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_make_per_channel_quantized_tensor",
                                    sig::_make_per_channel_quantized_tensor>::call(
            self, scale, zero_point, axis);
    };
    if (!on_device(self)) return host();
    if (scale.dim() != 1 || zero_point.shape() != scale.shape()) return host();
    if (axis < 0) axis += self.dim();
    if (axis < 0 || axis >= self.dim() || scale.size(0) != self.size(axis)) return host();
    // The scales are a small constant vector; read them once to reject a
    // non-positive scale before the quantizer is attached.
    Tensor sc_host = scale.to(Device(DeviceType::CPU)).to(DType::Float64).contiguous();
    const double* sp = sc_host.data_ptr<double>();
    for (int64_t i = 0; i < sc_host.numel(); ++i) {
        if (!(sp[i] > 0.0)) return host();
    }
    const DType qdt = quantized_dtype_for(self, "_make_per_channel_quantized_tensor");
    return quantized::make_qtensor(
        self.clone(), make_per_channel_affine_quantizer(scale, zero_point, axis, qdt), qdt);
}

// A fresh quantized allocation that copies the source tensor's scheme.
Tensor empty_quantized_kernel(const std::vector<int64_t>& size, const Tensor& qtensor,
                              std::optional<DType> dtype, std::optional<int64_t> layout,
                              std::optional<Device> device, std::optional<bool> pin_memory,
                              std::optional<int64_t> memory_format) {
    auto host = [&] {
        return cpu_fallback::Kernel<"empty_quantized", sig::empty_quantized>::call(
            size, qtensor, dtype, layout, device, pin_memory, memory_format);
    };
    (void)layout;
    (void)memory_format;
    if (!on_device(qtensor) || pin_memory.value_or(false)) return host();
    quantized::require_quantized(qtensor, "empty_quantized");
    const DType dt = dtype.value_or(qtensor.dtype());
    if (dt != qtensor.dtype()) return host();
    const Device target = device.value_or(qtensor.device());
    if (!target.is_privateuse1()) return host();
    Tensor out = empty_on(size, dt, index_of(target));
    const auto q = quantized::quantizer_of(qtensor);
    switch (q->qscheme()) {
        case kPerTensorAffine:
        case kPerTensorSymmetric:
            out.unsafeGetTensorImpl()->set_quantizer(
                make_per_tensor_affine_quantizer(q->scale(), q->zero_point(), dt));
            break;
        case kPerChannelAffine:
        case kPerChannelAffineFloatQParams:
            out.unsafeGetTensorImpl()->set_quantizer(make_per_channel_affine_quantizer(
                q->scales().to(target), q->zero_points().to(target), q->axis(), dt));
            break;
        default:
            return host();
    }
    return out;
}

// -- dynamic quantization --------------------------------------------------

// Scale and zero point that cover ``[x_min, x_max]`` on the integer grid: the
// shared affine derivation with the range narrowed to the requested window.
AffineParams dynamic_qparams(double x_min, double x_max, bool reduce_range,
                             int64_t qmin, int64_t qmax) {
    if (reduce_range) {
        qmin /= 2;
        qmax /= 2;
    }
    return choose_affine_params(x_min, x_max, qmin, qmax, /*symmetric=*/false);
}

// The affine parameters for a whole-tensor observer: the extremes come from the
// device reduction, the grid from the shared derivation over the [0, 255]
// window (halved when the caller asks for the reduced range).
std::tuple<double, int64_t> choose_qparams_per_tensor_kernel(const Tensor& self,
                                                             bool reduce_range) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_choose_qparams_per_tensor",
                                    sig::_choose_qparams_per_tensor>::call(self,
                                                                           reduce_range);
    };
    if (!self.device().is_privateuse1() || !isFloatingType(self.dtype()) ||
        self.numel() == 0 || has_negative_stride(self)) {
        return host();
    }
    const auto range = self.aminmax({}, false);
    if (!std::get<0>(range).device().is_privateuse1() ||
        !std::get<1>(range).device().is_privateuse1()) {
        return host();
    }
    const double x_min = std::get<0>(range).item().toDouble();
    const double x_max = std::get<1>(range).item().toDouble();
    const AffineParams qp = dynamic_qparams(x_min, x_max, reduce_range, /*qmin=*/0,
                                            /*qmax=*/255);
    return {qp.scale, qp.zero_point};
}

Tensor quantize_per_tensor_dynamic_kernel(const Tensor& self, DType dtype,
                                          bool reduce_range) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantize_per_tensor_dynamic",
                                    sig::quantize_per_tensor_dynamic>::call(
            self, dtype, reduce_range);
    };
    if (!self.device().is_privateuse1() || !isFloatingType(self.dtype()) ||
        self.numel() == 0 || has_negative_stride(self)) {
        return host();
    }
    if (dtype == DType::Float16) return self.to(DType::Float16);
    if (dtype != DType::QInt8 && dtype != DType::QUInt8) return host();
    const auto range = self.aminmax({}, false);
    if (!std::get<0>(range).device().is_privateuse1() ||
        !std::get<1>(range).device().is_privateuse1()) {
        return host();
    }
    const double x_min = std::get<0>(range).item().toDouble();
    const double x_max = std::get<1>(range).item().toDouble();
    const int64_t qmin = dtype == DType::QInt8 ? -128 : 0;
    const int64_t qmax = dtype == DType::QInt8 ? 127 : 255;
    const AffineParams qp = dynamic_qparams(x_min, x_max, reduce_range, qmin, qmax);
    return tensorplay::detail::redispatch_quantize_per_tensor_function(self, qp.scale,
                                                                      qp.zero_point,
                                                                      dtype);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUQuantizerKernels) {
    m.impl("q_scale", static_cast<sig::q_scale*>(&q_scale_kernel));
    m.impl("q_zero_point", static_cast<sig::q_zero_point*>(&q_zero_point_kernel));
    m.impl("q_per_channel_scales",
           static_cast<sig::q_per_channel_scales*>(&q_per_channel_scales_kernel));
    m.impl("q_per_channel_zero_points",
           static_cast<sig::q_per_channel_zero_points*>(&q_per_channel_zero_points_kernel));
    m.impl("q_per_channel_axis",
           static_cast<sig::q_per_channel_axis*>(&q_per_channel_axis_kernel));
    m.impl("qscheme", static_cast<sig::qscheme*>(&qscheme_kernel));
    m.impl("int_repr", static_cast<sig::int_repr*>(&int_repr_kernel));
    m.impl("dequantize.self", static_cast<sig::dequantize__self*>(&dequantize_self_kernel));
    m.impl("_empty_affine_quantized",
           static_cast<sig::_empty_affine_quantized*>(&empty_affine_quantized_kernel));
    m.impl("_empty_per_channel_affine_quantized",
           static_cast<sig::_empty_per_channel_affine_quantized*>(
               &empty_per_channel_affine_quantized_kernel));
    m.impl("_make_per_tensor_quantized_tensor",
           static_cast<sig::_make_per_tensor_quantized_tensor*>(
               &make_per_tensor_quantized_tensor_kernel));
    m.impl("_make_per_channel_quantized_tensor",
           static_cast<sig::_make_per_channel_quantized_tensor*>(
               &make_per_channel_quantized_tensor_kernel));
    m.impl("empty_quantized",
           static_cast<sig::empty_quantized*>(&empty_quantized_kernel));
    m.impl("quantize_per_tensor_dynamic",
           static_cast<sig::quantize_per_tensor_dynamic*>(
               &quantize_per_tensor_dynamic_kernel));
    m.impl("_choose_qparams_per_tensor",
           static_cast<sig::_choose_qparams_per_tensor*>(
               &choose_qparams_per_tensor_kernel));
}

}  // namespace npu
}  // namespace tensorplay