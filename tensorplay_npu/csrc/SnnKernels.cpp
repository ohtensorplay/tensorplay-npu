// Spiking-neuron surrogate gradients on the Ascend device.
//
// Each surrogate is a closed-form elementwise expression of the distance
// between the membrane potential and the threshold, so the whole family is
// assembled from device primitives.  The half-width types widen to float for
// the arithmetic and narrow back afterwards.

#include <cmath>
#include <optional>
#include <tuple>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

constexpr double kPi = 3.14159265358979323846;

Tensor fill_like(const Tensor& like, double value) {
    return Tensor::full_like(like, Scalar(value), DType::Float32);
}

Tensor sigmoid_surrogate(const Tensor& x, double alpha) {
    const Tensor s = x.mul(Scalar(alpha)).sigmoid();
    return s.mul(s.neg().add(Scalar(1.0))).mul(Scalar(alpha));
}

// The straight-through and the analytic surrogates share one entry point;
// the id picks the expression and the remaining scalars refine it.
Tensor snn_surrogate_grad_kernel(const Tensor& x, int64_t surrogate, double alpha, double beta,
                                 double w, double c, int64_t n, double T_period) {
    auto host = [&] {
        return cpu_fallback::Kernel<"snn_surrogate_grad", sig::snn_surrogate_grad>::call(
            x, surrogate, alpha, beta, w, c, n, T_period);
    };
    if (!x.device().is_privateuse1() || !is_native_float(x.dtype()) || surrogate < 0 ||
        surrogate > 14 || has_negative_stride(x)) {
        return host();
    }
    const DType dtype = x.dtype();
    if (x.numel() == 0) return Tensor::empty(x.sizes().vec(), dtype, x.device());
    const Tensor v = compute_operand(x, DType::Float32);

    Tensor out;
    switch (surrogate) {
        case 0:
            out = Tensor::ones_like(v, DType::Float32);
            break;
        case 1:
            out = sigmoid_surrogate(v, alpha);
            break;
        case 2: {
            const Tensor denom = v.mul(Scalar(alpha)).abs().add(Scalar(1.0));
            out = denom.mul(denom).reciprocal().mul(Scalar(alpha));
            break;
        }
        case 3: {
            const Tensor keep = v.abs().lt(Scalar(alpha));
            out = Tensor::where(keep, Tensor::ones_like(v, DType::Float32),
                                Tensor::zeros_like(v, DType::Float32));
            break;
        }
        case 4: {
            const Tensor ax = v.mul(Scalar(alpha));
            const Tensor denom =
                ax.mul(ax).mul(Scalar(kPi * kPi)).add(Scalar(1.0));
            out = denom.reciprocal().mul(Scalar(alpha));
            break;
        }
        case 5: {
            const Tensor ax = v.mul(Scalar(alpha));
            out = ax.mul(ax).neg().exp().mul(Scalar(alpha / std::sqrt(kPi)));
            break;
        }
        case 6: {
            const Tensor ax = v.abs().mul(Scalar(alpha));
            const Tensor left = ax.neg().add(Scalar(alpha));
            out = Tensor::where(ax.le(Scalar(1.0)), left,
                                Tensor::zeros_like(v, DType::Float32));
            break;
        }
        case 7: {
            const Tensor ax = v.abs().mul(Scalar(alpha));
            out = ax.neg().exp().mul(Scalar(alpha / 2.0));
            break;
        }
        case 8: {
            const Tensor d = v.abs().add(Scalar(1.0));
            out = d.mul(d).reciprocal().mul(Scalar(alpha));
            break;
        }
        case 9: {
            const Tensor d = v.abs().mul(Scalar(alpha)).add(Scalar(1.0));
            out = d.reciprocal().mul(Scalar(alpha));
            break;
        }
        case 10: {
            const Tensor keep = v.abs().lt(Scalar(w));
            out = Tensor::where(keep, fill_like(v, w == 0.0 ? 0.0 : 1.0 / (2.0 * w)),
                                fill_like(v, c));
            break;
        }
        case 11: {
            out = Tensor::where(v.ge(Scalar(0.0)), fill_like(v, w), fill_like(v, beta));
            break;
        }
        case 12: {
            const Tensor negative = v.lt(Scalar(0.0));
            const Tensor right =
                v.add(Scalar(1.0)).reciprocal().mul(Scalar(beta));
            out = Tensor::where(negative, sigmoid_surrogate(v, alpha), right);
            break;
        }
        case 13: {
            const Tensor base =
                v.abs().mul(Scalar(2.0 / (alpha - 1.0))).add(Scalar(1.0));
            out = base.pow(Scalar(-alpha));
            break;
        }
        default: {
            const double omega = 2.0 * kPi / T_period;
            Tensor acc = Tensor::zeros_like(v, DType::Float32);
            for (int64_t i = 1; i < n; ++i) {
                const Tensor term = v.mul(Scalar((2.0 * static_cast<double>(i) - 1.0) * omega)).cos();
                acc = acc.add(term);
            }
            out = acc.mul(Scalar(4.0 / T_period));
            break;
        }
    }
    if (!out.device().is_privateuse1()) return host();
    return dtype == DType::Float32 ? out : out.to(dtype);
}

// -- leaky integrate-and-fire ------------------------------------------------

bool lif_operands(const Tensor& input, const Tensor& v, const Tensor& decay,
                  const Tensor& threshold, const std::optional<Tensor>& v_reset,
                  int64_t surrogate) {
    const bool has_reset = v_reset.has_value() && v_reset->defined();
    return input.device().is_privateuse1() && v.device().is_privateuse1() &&
           decay.device().is_privateuse1() && threshold.device().is_privateuse1() &&
           (!has_reset || v_reset->device().is_privateuse1()) &&
           is_native_float(input.dtype()) && v.dtype() == input.dtype() &&
           surrogate >= 0 && surrogate <= 9 && !has_negative_stride(input) &&
           !has_negative_stride(v);
}

// One step of the neuron update: the membrane potential integrates the input,
// the spike is the threshold crossing, and the reset either subtracts the
// threshold (soft) or replaces the potential (hard).
std::tuple<Tensor, Tensor> snn_lif_step_kernel(
    const Tensor& input, const Tensor& v, const Tensor& decay, const Tensor& threshold,
    const std::optional<Tensor>& v_reset, int64_t surrogate, double alpha, bool detach_reset) {
    auto host = [&] {
        return cpu_fallback::Kernel<"snn_lif_step", sig::snn_lif_step>::call(
            input, v, decay, threshold, v_reset, surrogate, alpha, detach_reset);
    };
    if (!lif_operands(input, v, decay, threshold, v_reset, surrogate) ||
        input.sizes() != v.sizes()) {
        return host();
    }
    const DType dtype = input.dtype();
    if (input.numel() == 0) {
        return {Tensor::empty(input.sizes().vec(), dtype, input.device()),
                Tensor::empty(input.sizes().vec(), dtype, input.device())};
    }
    const bool has_reset = v_reset.has_value() && v_reset->defined();
    const Tensor th = threshold.to(dtype);
    const Tensor h = decay.to(dtype).mul(v).add(input);
    const Tensor spike = h.ge(th).to(dtype);
    Tensor v_new;
    if (has_reset) {
        v_new = h.mul(spike.neg().add(Scalar(1.0))).add(v_reset->to(dtype).mul(spike));
    } else {
        v_new = h.sub(th.mul(spike));
    }
    if (!spike.device().is_privateuse1() || !v_new.device().is_privateuse1()) return host();
    return {spike, v_new};
}

// The sequence runs the same update along the leading axis, keeping every
// spike and every post-reset potential.
std::tuple<Tensor, Tensor, Tensor> snn_lif_seq_kernel(
    const Tensor& input, const Tensor& v_init, const Tensor& decay, const Tensor& threshold,
    const std::optional<Tensor>& v_reset, int64_t surrogate, double alpha, bool detach_reset) {
    auto host = [&] {
        return cpu_fallback::Kernel<"snn_lif_seq", sig::snn_lif_seq>::call(
            input, v_init, decay, threshold, v_reset, surrogate, alpha, detach_reset);
    };
    const bool has_reset = v_reset.has_value() && v_reset->defined();
    const int64_t state_dims = input.dim() - 1;
    if (!lif_operands(input, input, decay, threshold, v_reset, surrogate) ||
        !v_init.device().is_privateuse1() || input.dim() < 2 ||
        v_init.dim() > state_dims || decay.dim() > state_dims ||
        threshold.dim() > state_dims) {
        return host();
    }
    const DType dtype = input.dtype();
    const int64_t steps = input.size(0);
    const std::vector<int64_t> state_shape(input.sizes().begin() + 1, input.sizes().end());
    const std::vector<int64_t> input_shape = input.sizes().vec();
    if (steps == 0) {
        return {Tensor::empty(input_shape, dtype, input.device()),
                v_init.to(dtype).expand(state_shape).contiguous(),
                Tensor::empty(input_shape, dtype, input.device())};
    }
    const Tensor th = threshold.to(dtype);
    const Tensor r = has_reset ? v_reset->to(dtype) : Tensor();
    Tensor v = v_init.to(dtype);
    std::vector<Tensor> spikes;
    std::vector<Tensor> trajectory;
    spikes.reserve(static_cast<size_t>(steps));
    trajectory.reserve(static_cast<size_t>(steps));
    for (int64_t step = 0; step < steps; ++step) {
        const Tensor x = input.select(0, step);
        const Tensor h = decay.to(dtype).mul(v).add(x);
        const Tensor spike = h.ge(th).to(dtype);
        v = has_reset ? h.mul(spike.neg().add(Scalar(1.0))).add(r.mul(spike))
                      : h.sub(th.mul(spike));
        if (!spike.device().is_privateuse1() || !v.device().is_privateuse1()) return host();
        spikes.push_back(spike);
        trajectory.push_back(v);
    }
    const Tensor all_spikes = Tensor::stack(spikes, 0);
    const Tensor all_states = Tensor::stack(trajectory, 0);
    if (!all_spikes.device().is_privateuse1() || !all_states.device().is_privateuse1()) {
        return host();
    }
    return {all_spikes, v, all_states};
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUSnnKernels) {
    m.impl("snn_surrogate_grad",
           static_cast<sig::snn_surrogate_grad*>(&snn_surrogate_grad_kernel));
    m.impl("snn_lif_step", static_cast<sig::snn_lif_step*>(&snn_lif_step_kernel));
    m.impl("snn_lif_seq", static_cast<sig::snn_lif_seq*>(&snn_lif_seq_kernel));
}

}  // namespace npu
}  // namespace tensorplay