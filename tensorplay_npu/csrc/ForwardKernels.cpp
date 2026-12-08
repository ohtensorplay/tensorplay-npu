// Forward-mode (jvp) rules through the device operators: every entry point
// takes the primal operands and their directional derivatives and returns the
// primal value next to the derivative of that value.

#include <tuple>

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

enum class Tangent { Neg, Exp, Log, Sin, Cos, Sqrt, Tanh, Sigmoid, Relu };
enum class PairRule { Add, Sub, Mul, Div, Pow };

// A primal and its tangent travel together: both live on the device, share one
// element type and one shape, and occupy the axis budget of a launch.
bool tangent_operand(const Tensor& primal, const Tensor& tangent) {
    return primal.device().is_privateuse1() && tangent.device().is_privateuse1() &&
           is_native_float(primal.dtype()) && primal.dtype() == tangent.dtype() &&
           primal.sizes().vec() == tangent.sizes().vec() &&
           primal.dim() <= kMaxAclDims && !has_negative_stride(primal) &&
           !has_negative_stride(tangent);
}

// The primal value and the derivative rule of one elementwise operator; the
// derivative is written as a product with the incoming tangent.
std::tuple<Tensor, Tensor> unary_tangent(const Tensor& a, const Tensor& da, Tangent rule) {
    switch (rule) {
        case Tangent::Neg:
            return {a.neg(), da.neg()};
        case Tangent::Exp: {
            const Tensor value = a.exp();
            return {value, value.mul(da)};
        }
        case Tangent::Log:
            return {a.log(), da.div(a)};
        case Tangent::Sin:
            return {a.sin(), a.cos().mul(da)};
        case Tangent::Cos:
            return {a.cos(), a.sin().neg().mul(da)};
        case Tangent::Sqrt: {
            const Tensor value = a.sqrt();
            return {value, da.div(value.mul(Scalar(2.0)))};
        }
        case Tangent::Tanh: {
            const Tensor value = a.tanh();
            // 1 - tanh(a)^2, the derivative of the hyperbolic tangent.
            const Tensor slope = value.mul(value).neg().add(Scalar(1.0));
            return {value, slope.mul(da)};
        }
        case Tangent::Sigmoid: {
            const Tensor value = a.sigmoid();
            const Tensor slope = value.neg().add(Scalar(1.0));
            return {value, value.mul(slope).mul(da)};
        }
        case Tangent::Relu: {
            const Tensor value = a.relu();
            return {value, Tensor::where(a.gt(Scalar(0.0)), da, Scalar(0.0))};
        }
    }
    return {a, da};
}

std::tuple<Tensor, Tensor> binary_tangent(const Tensor& a, const Tensor& da, const Tensor& b,
                                          const Tensor& db, PairRule rule) {
    switch (rule) {
        case PairRule::Add:
            return {a.add(b), da.add(db)};
        case PairRule::Sub:
            return {a.sub(b), da.sub(db)};
        case PairRule::Mul:
            return {a.mul(b), da.mul(b).add(a.mul(db))};
        case PairRule::Div: {
            const Tensor value = a.div(b);
            return {value, da.sub(value.mul(db)).div(b)};
        }
        case PairRule::Pow: {
            // The real logarithm of a non-positive base has no real part, so
            // only a strictly positive base can carry a real derivative.
            TP_CHECK(a.gt(Scalar(0.0)).all().item().to<bool>(),
                     "forward_pow: requires a strictly positive base");
            const Tensor value = a.pow(b);
            // r * (db * log(a) + b * da / a)
            const Tensor slope = db.mul(a.log()).add(b.mul(da).div(a));
            return {value, value.mul(slope)};
        }
    }
    return {a, da};
}

bool tangent_pair(const std::tuple<Tensor, Tensor>& pair) {
    return std::get<0>(pair).device().is_privateuse1() &&
           std::get<1>(pair).device().is_privateuse1();
}

template <typename Host>
std::tuple<Tensor, Tensor> unary_forward(const Tensor& a, const Tensor& da, Tangent rule,
                                         Host host) {
    if (!tangent_operand(a, da)) return host();
    const std::tuple<Tensor, Tensor> pair = unary_tangent(a, da, rule);
    return tangent_pair(pair) ? pair : host();
}

template <typename Host>
std::tuple<Tensor, Tensor> binary_forward(const Tensor& a, const Tensor& da, const Tensor& b,
                                          const Tensor& db, PairRule rule, Host host) {
    if (!tangent_operand(a, da) || !tangent_operand(b, db) || a.dtype() != b.dtype()) {
        return host();
    }
    const std::tuple<Tensor, Tensor> pair = binary_tangent(a, da, b, db, rule);
    return tangent_pair(pair) ? pair : host();
}

// -- elementwise rules -------------------------------------------------------

std::tuple<Tensor, Tensor> forward_neg_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Neg, [&] {
        return cpu_fallback::Kernel<"forward_neg", sig::forward_neg>::call(a, da);
    });
}

std::tuple<Tensor, Tensor> forward_exp_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Exp, [&] {
        return cpu_fallback::Kernel<"forward_exp", sig::forward_exp>::call(a, da);
    });
}

std::tuple<Tensor, Tensor> forward_log_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Log, [&] {
        return cpu_fallback::Kernel<"forward_log", sig::forward_log>::call(a, da);
    });
}

std::tuple<Tensor, Tensor> forward_sin_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Sin, [&] {
        return cpu_fallback::Kernel<"forward_sin", sig::forward_sin>::call(a, da);
    });
}

std::tuple<Tensor, Tensor> forward_cos_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Cos, [&] {
        return cpu_fallback::Kernel<"forward_cos", sig::forward_cos>::call(a, da);
    });
}

std::tuple<Tensor, Tensor> forward_sqrt_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Sqrt, [&] {
        return cpu_fallback::Kernel<"forward_sqrt", sig::forward_sqrt>::call(a, da);
    });
}

std::tuple<Tensor, Tensor> forward_tanh_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Tanh, [&] {
        return cpu_fallback::Kernel<"forward_tanh", sig::forward_tanh>::call(a, da);
    });
}

std::tuple<Tensor, Tensor> forward_sigmoid_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Sigmoid, [&] {
        return cpu_fallback::Kernel<"forward_sigmoid", sig::forward_sigmoid>::call(a, da);
    });
}

std::tuple<Tensor, Tensor> forward_relu_kernel(const Tensor& a, const Tensor& da) {
    return unary_forward(a, da, Tangent::Relu, [&] {
        return cpu_fallback::Kernel<"forward_relu", sig::forward_relu>::call(a, da);
    });
}

// -- binary rules ------------------------------------------------------------

std::tuple<Tensor, Tensor> forward_add_kernel(const Tensor& a, const Tensor& da,
                                              const Tensor& b, const Tensor& db) {
    return binary_forward(a, da, b, db, PairRule::Add, [&] {
        return cpu_fallback::Kernel<"forward_add", sig::forward_add>::call(a, da, b, db);
    });
}

std::tuple<Tensor, Tensor> forward_sub_kernel(const Tensor& a, const Tensor& da,
                                              const Tensor& b, const Tensor& db) {
    return binary_forward(a, da, b, db, PairRule::Sub, [&] {
        return cpu_fallback::Kernel<"forward_sub", sig::forward_sub>::call(a, da, b, db);
    });
}

std::tuple<Tensor, Tensor> forward_mul_kernel(const Tensor& a, const Tensor& da,
                                              const Tensor& b, const Tensor& db) {
    return binary_forward(a, da, b, db, PairRule::Mul, [&] {
        return cpu_fallback::Kernel<"forward_mul", sig::forward_mul>::call(a, da, b, db);
    });
}

std::tuple<Tensor, Tensor> forward_div_kernel(const Tensor& a, const Tensor& da,
                                              const Tensor& b, const Tensor& db) {
    return binary_forward(a, da, b, db, PairRule::Div, [&] {
        return cpu_fallback::Kernel<"forward_div", sig::forward_div>::call(a, da, b, db);
    });
}

std::tuple<Tensor, Tensor> forward_pow_kernel(const Tensor& a, const Tensor& da,
                                              const Tensor& b, const Tensor& db) {
    return binary_forward(a, da, b, db, PairRule::Pow, [&] {
        return cpu_fallback::Kernel<"forward_pow", sig::forward_pow>::call(a, da, b, db);
    });
}

// -- matrix rule -------------------------------------------------------------

// The matrix product carries the tangents of both factors: da * b collects the
// derivative through the first operand, a * db the one through the second.
std::tuple<Tensor, Tensor> forward_mm_kernel(const Tensor& a, const Tensor& da,
                                             const Tensor& b, const Tensor& db) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"forward_mm", sig::forward_mm>::call(a, da, b, db);
    };
    if (!tangent_operand(a, da) || !tangent_operand(b, db) || a.dtype() != b.dtype() ||
        a.dim() != 2 || b.dim() != 2 || a.size(1) != b.size(0)) {
        return host();
    }
    const Tensor value = a.mm(b);
    const Tensor tangent = da.mm(b).add(a.mm(db));
    if (!value.device().is_privateuse1() || !tangent.device().is_privateuse1()) return host();
    return std::make_tuple(value, tangent);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUForwardKernels) {
    m.impl("forward_neg", static_cast<sig::forward_neg*>(&forward_neg_kernel));
    m.impl("forward_exp", static_cast<sig::forward_exp*>(&forward_exp_kernel));
    m.impl("forward_log", static_cast<sig::forward_log*>(&forward_log_kernel));
    m.impl("forward_sin", static_cast<sig::forward_sin*>(&forward_sin_kernel));
    m.impl("forward_cos", static_cast<sig::forward_cos*>(&forward_cos_kernel));
    m.impl("forward_sqrt", static_cast<sig::forward_sqrt*>(&forward_sqrt_kernel));
    m.impl("forward_tanh", static_cast<sig::forward_tanh*>(&forward_tanh_kernel));
    m.impl("forward_sigmoid", static_cast<sig::forward_sigmoid*>(&forward_sigmoid_kernel));
    m.impl("forward_relu", static_cast<sig::forward_relu*>(&forward_relu_kernel));
    m.impl("forward_add", static_cast<sig::forward_add*>(&forward_add_kernel));
    m.impl("forward_sub", static_cast<sig::forward_sub*>(&forward_sub_kernel));
    m.impl("forward_mul", static_cast<sig::forward_mul*>(&forward_mul_kernel));
    m.impl("forward_div", static_cast<sig::forward_div*>(&forward_div_kernel));
    m.impl("forward_pow", static_cast<sig::forward_pow*>(&forward_pow_kernel));
    m.impl("forward_mm", static_cast<sig::forward_mm*>(&forward_mm_kernel));
}

} // namespace npu
} // namespace tensorplay
