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

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUSnnKernels) {
    m.impl("snn_surrogate_grad",
           static_cast<sig::snn_surrogate_grad*>(&snn_surrogate_grad_kernel));
}

}  // namespace npu
}  // namespace tensorplay