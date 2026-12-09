// Pseudo-quantization that keeps the storage type, forward and the mask it
// hands the backward pass.  The affine shift-and-round is one operator launch;
// the backward pass is a mask multiply.  The fused moving-average observer sits
// next to it: it folds the running extremes on the device and derives the
// parameters the same launch reads.

#include <algorithm>
#include <cmath>
#include <limits>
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

// -- fused moving-average observer and pseudo-quantization ------------------
//
// The observer folds the running extremes on the device: one extremum
// reduction over the observed axes and one elementwise running-average update
// per state tensor.  The affine parameters the pseudo-quantization reads are
// then derived from that (small) range on the host, where the parameter choice
// is defined in double precision, and written back into the caller's buffers;
// the quantization itself is the same device launch the standalone spelling
// uses.

struct AffineParams {
    double scale;
    int64_t zero_point;
};

// The affine grid that maps [min, max] onto [quant_min, quant_max].  The range
// is widened so zero stays exactly representable, a degenerate range takes the
// unit step, and the zero point is the anchor with the smaller accumulated
// error -- its side follows the symmetric flag when the range straddles zero.
AffineParams choose_affine_params(double min, double max, int64_t qmin, int64_t qmax,
                                  bool symmetric) {
    constexpr double kSmallScale = 6.1e-5;
    TP_CHECK(min <= max, "choose qparams: min must be <= max");
    if (min < 0 && max > 0 && symmetric) {
        const int64_t symmetric_qmin = -((qmax - qmin) / 2 + 1);
        const int64_t symmetric_qmax = (qmax - qmin) / 2;
        const double max_scale =
            std::max(std::fabs(min / static_cast<double>(symmetric_qmin)),
                     std::fabs(max / static_cast<double>(symmetric_qmax)));
        min = max_scale * static_cast<double>(symmetric_qmin);
        max = max_scale * static_cast<double>(symmetric_qmax);
    }
    min = std::min(min, 0.0);
    max = std::max(max, 0.0);
    TP_CHECK(qmin < qmax, "choose qparams: qmin must be < qmax");

    double scale = (max - min) / static_cast<double>(qmax - qmin);
    if (static_cast<float>(scale) == 0.0f ||
        std::isinf(1.0f / static_cast<float>(scale))) {
        scale = 0.1;
    }
    // A subnormal-range step would collapse the grid; widen the range instead.
    if (scale < kSmallScale) {
        const double original_scale = scale;
        scale = kSmallScale;
        if (min == 0.0) {
            max = kSmallScale * static_cast<double>(qmax - qmin);
        } else if (max == 0.0) {
            min = -kSmallScale * static_cast<double>(qmax - qmin);
        } else {
            const double amplifier = kSmallScale / original_scale;
            min *= amplifier;
            max *= amplifier;
        }
    }

    const double zero_point_from_min = static_cast<double>(qmin) - min / scale;
    const double zero_point_from_max = static_cast<double>(qmax) - max / scale;
    const double zero_point_from_min_error =
        std::abs(static_cast<double>(qmin)) - std::abs(min / scale);
    const double zero_point_from_max_error =
        std::abs(static_cast<double>(qmax)) - std::abs(max / scale);
    double anchor = zero_point_from_min_error < zero_point_from_max_error
                        ? zero_point_from_min
                        : zero_point_from_max;
    if (min < 0 && max > 0 && symmetric) {
        anchor = static_cast<double>(qmin + qmax) / 2.0;
    }

    int64_t zero_point = 0;
    if (anchor < static_cast<double>(qmin)) {
        zero_point = qmin;
    } else if (anchor > static_cast<double>(qmax)) {
        zero_point = qmax;
    } else {
        zero_point = static_cast<int64_t>(std::nearbyint(anchor));
    }
    return {scale, zero_point};
}

// A float32 running-range buffer: the observer state is always kept in float32.
bool observer_state(const Tensor& t) {
    return t.device().is_privateuse1() && t.dtype() == DType::Float32 &&
           !has_negative_stride(t);
}

// The running range as a flat float32 vector of one entry per observed channel.
Tensor channel_vector(const Tensor& t, int64_t channels) {
    Tensor v = t.dtype() == DType::Float32 ? t : t.to(DType::Float32);
    if (v.dim() != 1 || v.numel() != channels || !v.is_contiguous()) {
        v = v.contiguous().reshape({channels});
    }
    return v;
}

// A host tensor holding ``values`` in ``dtype``.
template <typename T>
Tensor host_values(const std::vector<int64_t>& sizes, DType dtype,
                   const std::vector<T>& values) {
    Tensor host = Tensor::full(sizes, Scalar(0), dtype);
    T* data = host.data_ptr<T>();
    for (size_t i = 0; i < values.size(); ++i) data[i] = values[i];
    return host;
}

std::tuple<Tensor, Tensor> fused_moving_avg_fq_helper_kernel(
    const Tensor& self, const Tensor& observer_on, const Tensor& fake_quant_on,
    Tensor& running_min, Tensor& running_max, Tensor& scale, Tensor& zero_point,
    double averaging_const, int64_t quant_min, int64_t quant_max, int64_t ch_axis,
    bool per_row_fake_quant, bool symmetric_quant) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_fused_moving_avg_obs_fq_helper",
                                    sig::_fused_moving_avg_obs_fq_helper>::call(
            self, observer_on, fake_quant_on, running_min, running_max, scale,
            zero_point, averaging_const, quant_min, quant_max, ch_axis,
            per_row_fake_quant, symmetric_quant);
    };
    if (!fake_quant_operand(self) || quant_min > quant_max || self.dim() == 0 ||
        self.numel() == 0 || ch_axis >= self.dim() ||
        (per_row_fake_quant && self.dim() < 2) || !observer_state(running_min) ||
        !observer_state(running_max) || !scale.device().is_privateuse1() ||
        !zero_point.device().is_privateuse1() || scale.dtype() != DType::Float32) {
        return host();
    }
    if (zero_point.dtype() != DType::Int64 && zero_point.dtype() != DType::Int32 &&
        zero_point.dtype() != DType::Float32) {
        return host();
    }

    const int64_t axis = ch_axis < 0 ? ch_axis + self.dim() : ch_axis;
    if (axis < 0 || axis >= self.dim()) return host();
    const int index = index_of(self.device());
    const int64_t channels = per_row_fake_quant ? self.size(axis) : 1;
    if ((running_min.numel() > 0 && running_min.numel() != channels) ||
        (running_max.numel() > 0 && running_max.numel() != channels)) {
        return host();
    }

    if (running_min.numel() == 0) {
        running_min = Tensor::full({channels},
                                   Scalar(std::numeric_limits<double>::infinity()),
                                   DType::Float32, self.device());
        running_max = Tensor::full({channels},
                                   Scalar(-std::numeric_limits<double>::infinity()),
                                   DType::Float32, self.device());
        scale.resize_({channels});
        zero_point.resize_({channels});
    }

    const bool observe =
        observer_on.to(Device(DeviceType::CPU)).item().to<int64_t>() != 0;
    const bool fake_on =
        fake_quant_on.to(Device(DeviceType::CPU)).item().to<int64_t>() != 0;

    if (observe) {
        // The observed axes: every element for the per-tensor observer, every
        // axis but the channel one for the per-row observer.
        auto extremes = [&]() -> std::tuple<Tensor, Tensor> {
            if (!per_row_fake_quant) return self.aminmax({}, false);
            Tensor y = self;
            if (self.dim() != 2) {
                std::vector<int64_t> dims(static_cast<size_t>(self.dim()));
                for (int64_t d = 0; d < self.dim(); ++d) dims[static_cast<size_t>(d)] = d;
                dims[static_cast<size_t>(axis)] = 0;
                dims[0] = axis;
                y = self.permute(dims);
            }
            std::vector<int64_t> axes;
            for (int64_t d = 1; d < y.dim(); ++d) axes.push_back(d);
            return y.contiguous().aminmax(axes, false);
        };
        auto range = extremes();
        Tensor low = channel_vector(std::get<0>(range), channels);
        Tensor high = channel_vector(std::get<1>(range), channels);
        if (!low.device().is_privateuse1() || !high.device().is_privateuse1()) return host();
        // An infinite entry means the state has not been observed yet, so it
        // takes the freshly observed extreme instead of blending with it.
        const Scalar rate(averaging_const);
        auto fold = [&](Tensor& running, const Tensor& current) {
            const Tensor previous = channel_vector(running, channels);
            const Tensor blended = previous.add(current.sub(previous).mul(rate));
            running.copy_(Tensor::where(previous.isinf(), current, blended));
        };
        fold(running_min, low);
        fold(running_max, high);
    }

    if (!fake_on) {
        Tensor mask = Tensor::ones(self.sizes().vec(), DType::Bool, self.device());
        return {self.clone(), mask};
    }

    // Derive the affine parameters from the running range.
    const Tensor host_min = channel_vector(running_min, channels)
                                .to(Device(DeviceType::CPU))
                                .contiguous();
    const Tensor host_max = channel_vector(running_max, channels)
                                .to(Device(DeviceType::CPU))
                                .contiguous();
    const float* mins = host_min.data_ptr<float>();
    const float* maxs = host_max.data_ptr<float>();
    std::vector<float> scale_values(static_cast<size_t>(channels));
    std::vector<int64_t> zero_values(static_cast<size_t>(channels));
    for (int64_t i = 0; i < channels; ++i) {
        const AffineParams qp =
            choose_affine_params(static_cast<double>(mins[i]),
                                 static_cast<double>(maxs[i]), quant_min, quant_max,
                                 symmetric_quant);
        scale_values[static_cast<size_t>(i)] = static_cast<float>(qp.scale);
        zero_values[static_cast<size_t>(i)] = qp.zero_point;
    }

    const Tensor host_scale =
        host_values<float>({channels}, DType::Float32, scale_values);
    scale.copy_(host_scale);
    switch (zero_point.dtype()) {
        case DType::Int64:
            zero_point.copy_(host_values<int64_t>({channels}, DType::Int64, zero_values));
            break;
        case DType::Int32: {
            std::vector<int32_t> narrowed(zero_values.begin(), zero_values.end());
            zero_point.copy_(host_values<int32_t>({channels}, DType::Int32, narrowed));
            break;
        }
        default: {
            std::vector<float> widened(zero_values.begin(), zero_values.end());
            zero_point.copy_(host_values<float>({channels}, DType::Float32, widened));
            break;
        }
    }

    // The quantization operand reads the zero point as a 32-bit integer.
    const std::vector<int32_t> code_points(zero_values.begin(), zero_values.end());
    Tensor sc = empty_on({channels}, DType::Float32, index);
    sc.copy_(host_scale);
    Tensor zp = empty_on({channels}, DType::Int32, index);
    zp.copy_(host_values<int32_t>({channels}, DType::Int32, code_points));
    return fake_quant_launch(
        self, sc, zp, 1.0f,
        per_row_fake_quant ? std::optional<int64_t>(axis) : std::nullopt, quant_min,
        quant_max);
}

Tensor fused_moving_avg_fake_quant_kernel(
    const Tensor& self, const Tensor& observer_on, const Tensor& fake_quant_on,
    Tensor& running_min, Tensor& running_max, Tensor& scale, Tensor& zero_point,
    double averaging_const, int64_t quant_min, int64_t quant_max, int64_t ch_axis,
    bool per_row_fake_quant, bool symmetric_quant) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fused_moving_avg_obs_fake_quant",
                                    sig::fused_moving_avg_obs_fake_quant>::call(
            self, observer_on, fake_quant_on, running_min, running_max, scale,
            zero_point, averaging_const, quant_min, quant_max, ch_axis,
            per_row_fake_quant, symmetric_quant);
    };
    if (self.numel() == 0) return self.clone();
    const bool on_device =
        fake_quant_operand(self) && observer_state(running_min) &&
        observer_state(running_max) && scale.device().is_privateuse1() &&
        zero_point.device().is_privateuse1() && scale.dtype() == DType::Float32;
    if (!on_device) return host();
    return std::get<0>(fused_moving_avg_fq_helper_kernel(
        self, observer_on, fake_quant_on, running_min, running_max, scale, zero_point,
        averaging_const, quant_min, quant_max, ch_axis, per_row_fake_quant,
        symmetric_quant));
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
    m.impl("_fused_moving_avg_obs_fq_helper",
           static_cast<sig::_fused_moving_avg_obs_fq_helper*>(
               &fused_moving_avg_fq_helper_kernel));
    m.impl("fused_moving_avg_obs_fake_quant",
           static_cast<sig::fused_moving_avg_obs_fake_quant*>(
               &fused_moving_avg_fake_quant_kernel));
}

}  // namespace npu
}  // namespace tensorplay