// Elementwise unary math and activations through the Ascend operator
// library, with the backward kernels autograd calls for the activations.

#include <cmath>
#include <limits>
#include <optional>
#include <string>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

bool native_operand(const Tensor& t) {
    return t.device().is_privateuse1() && is_native_float(t.dtype()) &&
           t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

// One dense pass from ``self`` into a fresh result; ``extra`` arguments sit
// between the input and the output, as the operator declares them.
template <typename... Extra>
Tensor unary(const Tensor& self, const OpApi& api, Extra... extra) {
    const int index = index_of(self.device());
    const Tensor x = compute_operand(self, self.dtype());
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef input = args.tensor(x);
    const AclTensorRef result = args.tensor(out);
    api.run(index, input, extra..., result);
    return out;
}

// ``grad`` flowed back through a single-input operator.
Tensor backward1(const Tensor& grad, const Tensor& a, const OpApi& api) {
    const int index = index_of(grad.device());
    const DType dtype = grad.dtype();
    const Tensor dy = compute_operand(grad, dtype);
    const Tensor da = compute_operand(a, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef ar = args.tensor(da);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, ar, dxr);
    return dx;
}

#define TP_NPU_UNARY(NAME, API, SYM)                                              \
    Tensor NAME##_kernel(const Tensor& self) {                                    \
        static const OpApi api(API);                                              \
        if (!native_operand(self) || !api.valid()) {                              \
            return cpu_fallback::Kernel<#SYM, sig::SYM>::call(self);              \
        }                                                                         \
        return unary(self, api);                                                  \
    }

TP_NPU_UNARY(exp, "aclnnExp", exp)
TP_NPU_UNARY(log, "aclnnLog", log)
TP_NPU_UNARY(sqrt, "aclnnSqrt", sqrt)
TP_NPU_UNARY(rsqrt, "aclnnRsqrt", rsqrt)
TP_NPU_UNARY(neg, "aclnnNeg", neg)
TP_NPU_UNARY(abs, "aclnnAbs", abs)
TP_NPU_UNARY(relu, "aclnnRelu", relu)
TP_NPU_UNARY(sigmoid, "aclnnSigmoid", sigmoid)
TP_NPU_UNARY(tanh, "aclnnTanh", tanh)
TP_NPU_UNARY(silu, "aclnnSilu", silu)
// Trigonometric and hyperbolic extensions.
TP_NPU_UNARY(sin, "aclnnSin", sin)
TP_NPU_UNARY(cos, "aclnnCos", cos)
TP_NPU_UNARY(tan, "aclnnTan", tan)
TP_NPU_UNARY(asin, "aclnnAsin", asin)
TP_NPU_UNARY(acos, "aclnnAcos", acos)
TP_NPU_UNARY(atan, "aclnnAtan", atan)
TP_NPU_UNARY(sinh, "aclnnSinh", sinh)
TP_NPU_UNARY(cosh, "aclnnCosh", cosh)
TP_NPU_UNARY(asinh, "aclnnAsinh", asinh)
TP_NPU_UNARY(acosh, "aclnnAcosh", acosh)
TP_NPU_UNARY(atanh, "aclnnAtanh", atanh)
// Rounding ops support Float64 (Double) natively on CANN as well as Float16/BFloat16/Float32.
bool native_round_operand(const Tensor& t) {
    return t.device().is_privateuse1() &&
           (is_native_float(t.dtype()) || t.dtype() == DType::Float64) &&
           t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

#define TP_NPU_UNARY_ROUND(NAME, API, SYM)                                        \
    Tensor NAME##_kernel(const Tensor& self) {                                    \
        static const OpApi api(API);                                              \
        if (!native_round_operand(self) || !api.valid()) {                        \
            return cpu_fallback::Kernel<#SYM, sig::SYM>::call(self);              \
        }                                                                         \
        return unary(self, api);                                                  \
    }

// Rounding and remaining math.
TP_NPU_UNARY_ROUND(ceil, "aclnnCeil", ceil)
TP_NPU_UNARY_ROUND(floor, "aclnnFloor", floor)
TP_NPU_UNARY_ROUND(round, "aclnnRound", round)
TP_NPU_UNARY_ROUND(trunc, "aclnnTrunc", trunc)
TP_NPU_UNARY(log1p, "aclnnLog1p", log1p)
TP_NPU_UNARY(log2, "aclnnLog2", log2)
TP_NPU_UNARY(log10, "aclnnLog10", log10)
TP_NPU_UNARY(expm1, "aclnnExpm1", expm1)
TP_NPU_UNARY(sign, "aclnnSign", sign)
TP_NPU_UNARY(erf, "aclnnErf", erf)
TP_NPU_UNARY(erfc, "aclnnErfc", erfc)
TP_NPU_UNARY(sinc, "aclnnSinc", sinc)
// Powers, fractions and reciprocals.
TP_NPU_UNARY(exp2, "aclnnExp2", exp2)
TP_NPU_UNARY(frac, "aclnnFrac", frac)
TP_NPU_UNARY(reciprocal, "aclnnReciprocal", reciprocal)
TP_NPU_UNARY(erfinv, "aclnnErfinv", erfinv)
// The dedicated operator is missing on some devices (its workspace query
// answers "not implemented"), and the product reads the same elementwise.
Tensor square_kernel(const Tensor& self) {
    if (!native_operand(self)) return cpu_fallback::Kernel<"square", sig::square>::call(self);
    return self.mul(self);
}
// Squares, and the two logarithmic gamma spellings.
TP_NPU_UNARY(lgamma, "aclnnLgamma", lgamma)
TP_NPU_UNARY(digamma, "aclnnDigamma", digamma)
// ``sgn`` agrees with ``sign`` for real values, which is all the device takes.
TP_NPU_UNARY(sgn, "aclnnSign", sgn)
// The inverse of the standard normal distribution function.
TP_NPU_UNARY(ndtri, "aclnnNdtri", ndtri)
// The angle each element makes with the positive real axis: zero on the
// non-negative side, pi on the other.
TP_NPU_UNARY(angle, "aclnnAngleV2", angle)
#undef TP_NPU_UNARY

// -- standard normal distribution -------------------------------------------

// Phi(x) = 0.5 erfc(-x/sqrt(2)).  The complementary error function keeps the
// whole left tail instead of cancelling (1 + erf(x/sqrt(2))) away.
Tensor ndtr_kernel(const Tensor& self) {
    auto host = [&]() { return cpu_fallback::Kernel<"ndtr", sig::ndtr>::call(self); };
    if (!native_operand(self)) return host();
    const Tensor shifted = self.mul(Scalar(-0.70710678118654752440));
    const Tensor out = erfc_kernel(shifted).mul(Scalar(0.5));
    return native_operand(out) ? out : host();
}

// -- reciprocals of the circular functions ----------------------------------

// ``sec``, ``csc`` and ``cot`` are the reciprocals of the cosine, sine and
// tangent: a trigonometric pass followed by a reciprocal pass, both in the
// operand's own width.
Tensor sec_kernel(const Tensor& self) {
    if (!native_operand(self)) return cpu_fallback::Kernel<"sec", sig::sec>::call(self);
    return reciprocal_kernel(cos_kernel(self));
}

Tensor csc_kernel(const Tensor& self) {
    if (!native_operand(self)) return cpu_fallback::Kernel<"csc", sig::csc>::call(self);
    return reciprocal_kernel(sin_kernel(self));
}

Tensor cot_kernel(const Tensor& self) {
    if (!native_operand(self)) return cpu_fallback::Kernel<"cot", sig::cot>::call(self);
    return reciprocal_kernel(tan_kernel(self));
}

// -- entr -------------------------------------------------------------------

// ``-x log(x)`` above zero, zero at zero and negative infinity below it; a
// not-a-number operand stays not-a-number.  The cases are picked with masks,
// so the pass stays elementwise.
Tensor entr_kernel(const Tensor& self) {
    auto host = [&]() { return cpu_fallback::Kernel<"entr", sig::entr>::call(self); };
    if (!native_operand(self)) return host();
    const Tensor x = self;
    const Tensor positive = log_kernel(x).mul(x).neg();
    Tensor out = Tensor::where(x.gt(Scalar(0.0)), positive,
                               Scalar(-std::numeric_limits<double>::infinity()));
    out = Tensor::where(x.eq(Scalar(0.0)), Scalar(0.0), out);
    out = Tensor::where(x.isnan(), x, out);
    return native_operand(out) ? out : host();
}

// In-place elementwise math.  Operators with a writing variant update the
// operand where it lies; the rest compute a fresh result and copy it back over
// the operand.
#define TP_NPU_UNARY_INPLACE(NAME, API_IN, API_PLAIN, SYM)                        \
    Tensor& NAME##__kernel(Tensor& self) {                                        \
        static const OpApi inplace(API_IN);                                       \
        static const OpApi plain(API_PLAIN);                                      \
        if (!native_operand(self)) {                                              \
            return cpu_fallback::Kernel<#SYM "_", sig::SYM##_>::call(self);       \
        }                                                                         \
        if (self.is_contiguous() && inplace.valid()) {                            \
            AclArgs args;                                                         \
            const AclTensorRef selfr = args.tensor(self);                         \
            inplace.run(index_of(self.device()), selfr);                          \
            return self;                                                          \
        }                                                                         \
        if (!plain.valid()) {                                                     \
            return cpu_fallback::Kernel<#SYM "_", sig::SYM##_>::call(self);       \
        }                                                                         \
        if (self.is_contiguous()) {                                               \
            /* The reading form writes its result where it reads.  The two */   \
            /* operands describe the same box through descriptors of their */    \
            /* own, which keeps the call a single dense pass: an elementwise */  \
            /* step reads its source before it writes that position. */          \
            AclArgs args;                                                         \
            const AclTensorRef input = args.tensor(self);                         \
            const AclTensorRef result = args.tensor(self);                        \
            plain.run(index_of(self.device()), input, result);                    \
            return self;                                                          \
        }                                                                         \
        const Tensor result = unary(self, plain);                                 \
        strided_copy(self, result);                                               \
        return self;                                                              \
    }

TP_NPU_UNARY_INPLACE(exp, "aclnnInplaceExp", "aclnnExp", exp)
TP_NPU_UNARY_INPLACE(log, "", "aclnnLog", log)
TP_NPU_UNARY_INPLACE(sqrt, "aclnnInplaceSqrt", "aclnnSqrt", sqrt)
TP_NPU_UNARY_INPLACE(rsqrt, "aclnnInplaceRsqrt", "aclnnRsqrt", rsqrt)
TP_NPU_UNARY_INPLACE(neg, "", "aclnnNeg", neg)
TP_NPU_UNARY_INPLACE(abs, "", "aclnnAbs", abs)
TP_NPU_UNARY_INPLACE(sigmoid, "aclnnInplaceSigmoid", "aclnnSigmoid", sigmoid)
TP_NPU_UNARY_INPLACE(tanh, "", "aclnnTanh", tanh)
TP_NPU_UNARY_INPLACE(sin, "aclnnInplaceSin", "aclnnSin", sin)
TP_NPU_UNARY_INPLACE(cos, "aclnnInplaceCos", "aclnnCos", cos)
TP_NPU_UNARY_INPLACE(tan, "aclnnInplaceTan", "aclnnTan", tan)
TP_NPU_UNARY_INPLACE(asin, "aclnnInplaceAsin", "aclnnAsin", asin)
TP_NPU_UNARY_INPLACE(acos, "aclnnInplaceAcos", "aclnnAcos", acos)
TP_NPU_UNARY_INPLACE(atan, "aclnnInplaceAtan", "aclnnAtan", atan)
TP_NPU_UNARY_INPLACE(sinh, "aclnnInplaceSinh", "aclnnSinh", sinh)
TP_NPU_UNARY_INPLACE(cosh, "aclnnInplaceCosh", "aclnnCosh", cosh)
TP_NPU_UNARY_INPLACE(asinh, "aclnnInplaceAsinh", "aclnnAsinh", asinh)
TP_NPU_UNARY_INPLACE(acosh, "aclnnInplaceAcosh", "aclnnAcosh", acosh)
TP_NPU_UNARY_INPLACE(atanh, "aclnnInplaceAtanh", "aclnnAtanh", atanh)
TP_NPU_UNARY_INPLACE(ceil, "", "aclnnCeil", ceil)
TP_NPU_UNARY_INPLACE(floor, "", "aclnnFloor", floor)
TP_NPU_UNARY_INPLACE(round, "", "aclnnRound", round)
TP_NPU_UNARY_INPLACE(trunc, "", "aclnnTrunc", trunc)
TP_NPU_UNARY_INPLACE(log1p, "aclnnInplaceLog1p", "aclnnLog1p", log1p)
TP_NPU_UNARY_INPLACE(log2, "aclnnInplaceLog2", "aclnnLog2", log2)
TP_NPU_UNARY_INPLACE(log10, "aclnnInplaceLog10", "aclnnLog10", log10)
TP_NPU_UNARY_INPLACE(expm1, "aclnnInplaceExpm1", "aclnnExpm1", expm1)
TP_NPU_UNARY_INPLACE(sign, "", "aclnnSign", sign)
TP_NPU_UNARY_INPLACE(erf, "aclnnInplaceErf", "aclnnErf", erf)
TP_NPU_UNARY_INPLACE(erfc, "aclnnInplaceErfc", "aclnnErfc", erfc)
TP_NPU_UNARY_INPLACE(sinc, "aclnnInplaceSinc", "aclnnSinc", sinc)
TP_NPU_UNARY_INPLACE(exp2, "aclnnInplaceExp2", "aclnnExp2", exp2)
TP_NPU_UNARY_INPLACE(frac, "aclnnInplaceFrac", "aclnnFrac", frac)
TP_NPU_UNARY_INPLACE(reciprocal, "aclnnInplaceReciprocal", "aclnnReciprocal", reciprocal)
TP_NPU_UNARY_INPLACE(erfinv, "aclnnInplaceErfinv", "aclnnErfinv", erfinv)
Tensor& square__kernel(Tensor& self) {
    if (!native_operand(self)) return cpu_fallback::Kernel<"square_", sig::square_>::call(self);
    // The product is one elementwise pass: a contiguous operand reads and
    // writes the same box through descriptors of their own.
    static const OpApi api("aclnnMul");
    if (self.is_contiguous() && api.valid()) {
        if (self.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        const AclTensorRef yr = args.tensor(self);
        const AclTensorRef orr = args.tensor(self);
        api.run(index_of(self.device()), xr, yr, orr);
        return self;
    }
    const Tensor result = self.mul(self);
    strided_copy(self, result);
    return self;
}
TP_NPU_UNARY_INPLACE(lgamma, "", "aclnnLgamma", lgamma)
TP_NPU_UNARY_INPLACE(digamma, "", "aclnnDigamma", digamma)
TP_NPU_UNARY_INPLACE(sgn, "", "aclnnSign", sgn)
TP_NPU_UNARY_INPLACE(silu, "", "aclnnSilu", silu)
#undef TP_NPU_UNARY_INPLACE

// ``signbit`` reports whether the sign bit of each element is set, so its
// result is boolean and the type does not follow the operand.
Tensor signbit_kernel(const Tensor& self) {
    static const OpApi api("aclnnSignbit");
    if (!native_operand(self) || self.dim() == 0 || !api.valid()) {
        return cpu_fallback::Kernel<"signbit", sig::signbit>::call(self);
    }
    const int index = index_of(self.device());
    const Tensor x = compute_operand(self, self.dtype());
    Tensor out = empty_on(x.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef input = args.tensor(x);
    const AclTensorRef result = args.tensor(out);
    api.run(index, input, result);
    return out;
}

Tensor& relu__kernel(Tensor& self) {
    static const OpApi inplace("aclnnInplaceRelu");
    static const OpApi plain("aclnnRelu");
    if (!native_operand(self)) return cpu_fallback::Kernel<"relu_", sig::relu_>::call(self);
    if (self.is_contiguous() && inplace.valid()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        inplace.run(index_of(self.device()), selfr);
        return self;
    }
    if (!plain.valid()) return cpu_fallback::Kernel<"relu_", sig::relu_>::call(self);
    const Tensor result = unary(self, plain);
    strided_copy(self, result);
    return self;
}

Tensor gelu_kernel(const Tensor& self, const std::string& approximate) {
    // The plain form has a dedicated single-pass entry; only the hyperbolic
    // approximation needs the mode argument.
    static const OpApi exact_api("aclnnGelu");
    static const OpApi tanh_api("aclnnGeluV2");
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"gelu", sig::gelu>::call(self, approximate);
    }
    if (approximate == "tanh") {
        if (!tanh_api.valid()) {
            return cpu_fallback::Kernel<"gelu", sig::gelu>::call(self, approximate);
        }
        return unary(self, tanh_api, static_cast<int64_t>(1));
    }
    if (!exact_api.valid()) {
        return cpu_fallback::Kernel<"gelu", sig::gelu>::call(self, approximate);
    }
    return unary(self, exact_api);
}

Tensor threshold_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                 const Scalar& threshold) {
    static const OpApi api("aclnnThresholdBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"threshold_backward", sig::threshold_backward>::call(
            grad_output, self, threshold);
    }
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, args.scalar(threshold, dtype), dxr);
    return dx;
}

Tensor sigmoid_backward_kernel(const Tensor& grad_output, const Tensor& output) {
    static const OpApi api("aclnnSigmoidBackward");
    if (!native_operand(grad_output) || !native_operand(output) || !api.valid() ||
        grad_output.dtype() != output.dtype() ||
        grad_output.sizes().vec() != output.sizes().vec()) {
        return cpu_fallback::Kernel<"sigmoid_backward", sig::sigmoid_backward>::call(grad_output,
                                                                                     output);
    }
    return backward1(grad_output, output, api);
}

Tensor tanh_backward_kernel(const Tensor& grad_output, const Tensor& output) {
    static const OpApi api("aclnnTanhBackward");
    if (!native_operand(grad_output) || !native_operand(output) || !api.valid() ||
        grad_output.dtype() != output.dtype() ||
        grad_output.sizes().vec() != output.sizes().vec()) {
        return cpu_fallback::Kernel<"tanh_backward", sig::tanh_backward>::call(grad_output,
                                                                               output);
    }
    return backward1(grad_output, output, api);
}

Tensor gelu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                            const std::string& approximate) {
    static const OpApi api("aclnnGeluBackwardV2");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype()) {
        return cpu_fallback::Kernel<"gelu_backward", sig::gelu_backward>::call(grad_output, self,
                                                                               approximate);
    }
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    char mode[] = "none";
    if (approximate == "tanh") {
        mode[0] = 't';
        mode[1] = 'a';
        mode[2] = 'n';
        mode[3] = 'h';
        mode[4] = '\0';
    }
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, static_cast<char*>(mode), dxr);
    return dx;
}

Tensor silu_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    static const OpApi api("aclnnSiluBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype()) {
        return cpu_fallback::Kernel<"silu_backward", sig::silu_backward>::call(grad_output, self);
    }
    return backward1(grad_output, self, api);
}

// Without a scale factor the gate is the logistic-weighted identity, which is
// the same value the logistic unit answers.
Tensor swish_kernel(const Tensor& self) { return silu_kernel(self); }

// -- logit -------------------------------------------------------------------

// ``log(p / (1 - p))`` clamped by ``eps``; a negative eps clamps the closed
// unit interval, which the operator reads as its default.
Tensor logit_kernel(const Tensor& self, const std::optional<Scalar>& eps) {
    static const OpApi api("aclnnLogit");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"logit", sig::logit>::call(self, eps);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    const double eps_value = eps.has_value() ? eps->toDouble() : -1.0;
    api.run(index, xr, eps_value, outr);
    return out;
}

// The activation and the logit have no writing operator in the library, so
// they compute a fresh result and land it back over the operand.
// Neither has a writing entry of its own, so a dense operand is updated by the
// reading entry writing its result back over the operand's own storage.
Tensor& gelu__kernel(Tensor& self, const std::string& approximate) {
    static const OpApi api("aclnnGeluV2");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"gelu_", sig::gelu_>::call(self, approximate);
    }
    if (self.numel() == 0) return self;
    if (self.is_contiguous()) {
        const int64_t mode = approximate == "tanh" ? 1 : 0;
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef result = args.tensor(self);
        api.run(index_of(self.device()), selfr, mode, result);
        return self;
    }
    strided_copy(self, gelu_kernel(self, approximate));
    return self;
}

Tensor& logit__kernel(Tensor& self, const std::optional<Scalar>& eps) {
    static const OpApi api("aclnnLogit");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"logit_", sig::logit_>::call(self, eps);
    }
    if (self.numel() == 0) return self;
    if (self.is_contiguous()) {
        const double eps_value = eps.has_value() ? eps->toDouble() : -1.0;
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef result = args.tensor(self);
        api.run(index_of(self.device()), selfr, eps_value, result);
        return self;
    }
    strided_copy(self, logit_kernel(self, eps));
    return self;
}

Tensor logit_backward_kernel(const Tensor& grad_output, const Tensor& self,
                             const std::optional<Scalar>& eps) {
    static const OpApi api("aclnnLogitGrad");
    if (!native_operand(grad_output) || !native_operand(self) ||
        grad_output.dtype() != self.dtype() || !api.valid()) {
        return cpu_fallback::Kernel<"logit_backward", sig::logit_backward>::call(
            grad_output, self, eps);
    }
    const int index = index_of(self.device());
    Tensor dx = empty_on(self.sizes().vec(), self.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef dyr = args.tensor(grad_output);
    const AclTensorRef dxr = args.tensor(dx);
    const double eps_value = eps.has_value() ? eps->toDouble() : -1.0;
    api.run(index, xr, dyr, eps_value, dxr);
    return dx;
}

// -- nan and infinity rewriting ---------------------------------------------

namespace {

// The widest finite magnitude of a floating element type, used when the
// caller names no replacement for an infinity.
float nan_to_num_limit(DType dtype, bool positive) {
    switch (dtype) {
        case DType::Float64:
            return positive ? 1.7976931348623157e308f : -1.7976931348623157e308f;
        case DType::Float16:
            return positive ? 65504.0f : -65504.0f;
        case DType::BFloat16:
            return positive ? 3.3895314e38f : -3.3895314e38f;
        default:
            return positive ? 3.4028235e38f : -3.4028235e38f;
    }
}

bool nan_to_num_operand(const Tensor& self) {
    return self.device().is_privateuse1() && is_native_float(self.dtype()) &&
           !has_negative_stride(self);
}

}  // namespace

Tensor nan_to_num_kernel(const Tensor& self, const Scalar& nan,
                         const std::optional<Scalar>& posinf,
                         const std::optional<Scalar>& neginf) {
    static const OpApi api("aclnnNanToNum");
    if (!nan_to_num_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"nan_to_num", sig::nan_to_num>::call(self, nan, posinf,
                                                                          neginf);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    const float pos = posinf.has_value() ? static_cast<float>(posinf->toDouble())
                                         : nan_to_num_limit(self.dtype(), true);
    const float neg = neginf.has_value() ? static_cast<float>(neginf->toDouble())
                                         : nan_to_num_limit(self.dtype(), false);
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, static_cast<float>(nan.toDouble()), pos, neg, outr);
    return out;
}

// The writing form rewrites the operand in place through the matching
// in-place operator.
Tensor& nan_to_num_kernel_(Tensor& self, const Scalar& nan,
                           const std::optional<Scalar>& posinf,
                           const std::optional<Scalar>& neginf) {
    static const OpApi api("aclnnInplaceNanToNum");
    if (!nan_to_num_operand(self) || !self.is_contiguous() || !api.valid()) {
        return cpu_fallback::Kernel<"nan_to_num_", sig::nan_to_num_>::call(self, nan, posinf,
                                                                            neginf);
    }
    const float pos = posinf.has_value() ? static_cast<float>(posinf->toDouble())
                                         : nan_to_num_limit(self.dtype(), true);
    const float neg = neginf.has_value() ? static_cast<float>(neginf->toDouble())
                                         : nan_to_num_limit(self.dtype(), false);
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    api.run(index_of(self.device()), xr, static_cast<float>(nan.toDouble()), pos, neg);
    return self;
}

// -- legacy spellings of the elementwise operators ---------------------------

// ``negative`` and ``absolute`` are the negating and the absolute value; the
// inverse circular and hyperbolic names are the arc functions.
Tensor negative_kernel(const Tensor& self) { return neg_kernel(self); }
Tensor& negative__kernel(Tensor& self) { return neg__kernel(self); }
Tensor absolute_kernel(const Tensor& self) { return abs_kernel(self); }
Tensor& absolute__kernel(Tensor& self) { return abs__kernel(self); }

Tensor arccos_kernel(const Tensor& self) { return acos_kernel(self); }
Tensor& arccos__kernel(Tensor& self) { return acos__kernel(self); }
Tensor arcsin_kernel(const Tensor& self) { return asin_kernel(self); }
Tensor& arcsin__kernel(Tensor& self) { return asin__kernel(self); }
Tensor arctan_kernel(const Tensor& self) { return atan_kernel(self); }
Tensor& arctan__kernel(Tensor& self) { return atan__kernel(self); }
Tensor arccosh_kernel(const Tensor& self) { return acosh_kernel(self); }
Tensor& arccosh__kernel(Tensor& self) { return acosh__kernel(self); }
Tensor arcsinh_kernel(const Tensor& self) { return asinh_kernel(self); }
Tensor& arcsinh__kernel(Tensor& self) { return asinh__kernel(self); }
Tensor arctanh_kernel(const Tensor& self) { return atanh_kernel(self); }
Tensor& arctanh__kernel(Tensor& self) { return atanh__kernel(self); }

// -- degree and radian -------------------------------------------------------

// A change of unit is one scaled pass; the factor is the exact ratio the
// conversion defines, and the writing form lands the scaled copy back.
constexpr double kRadiansPerDegree = 0.017453292519943295769236907684886127134428718885417;
constexpr double kDegreesPerRadian = 57.295779513082320876798154814105170332405472466564;

Tensor deg2rad_kernel(const Tensor& self) {
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"deg2rad", sig::deg2rad>::call(self);
    }
    return self.mul(Scalar(kRadiansPerDegree));
}

Tensor& deg2rad__kernel(Tensor& self) {
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"deg2rad_", sig::deg2rad_>::call(self);
    }
    return self.mul_(Scalar(kRadiansPerDegree));
}

Tensor rad2deg_kernel(const Tensor& self) {
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"rad2deg", sig::rad2deg>::call(self);
    }
    return self.mul(Scalar(kDegreesPerRadian));
}

Tensor& rad2deg__kernel(Tensor& self) {
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"rad2deg_", sig::rad2deg_>::call(self);
    }
    return self.mul_(Scalar(kDegreesPerRadian));
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUUnaryKernels) {
    m.impl("exp", static_cast<sig::exp*>(&exp_kernel));
    m.impl("log", static_cast<sig::log*>(&log_kernel));
    m.impl("sqrt", static_cast<sig::sqrt*>(&sqrt_kernel));
    m.impl("rsqrt", static_cast<sig::rsqrt*>(&rsqrt_kernel));
    m.impl("neg", static_cast<sig::neg*>(&neg_kernel));
    m.impl("abs", static_cast<sig::abs*>(&abs_kernel));
    m.impl("negative", static_cast<sig::negative*>(&negative_kernel));
    m.impl("negative_", static_cast<sig::negative_*>(&negative__kernel));
    m.impl("absolute", static_cast<sig::absolute*>(&absolute_kernel));
    m.impl("absolute_", static_cast<sig::absolute_*>(&absolute__kernel));
    m.impl("arccos", static_cast<sig::arccos*>(&arccos_kernel));
    m.impl("arccos_", static_cast<sig::arccos_*>(&arccos__kernel));
    m.impl("arcsin", static_cast<sig::arcsin*>(&arcsin_kernel));
    m.impl("arcsin_", static_cast<sig::arcsin_*>(&arcsin__kernel));
    m.impl("arctan", static_cast<sig::arctan*>(&arctan_kernel));
    m.impl("arctan_", static_cast<sig::arctan_*>(&arctan__kernel));
    m.impl("arccosh", static_cast<sig::arccosh*>(&arccosh_kernel));
    m.impl("arccosh_", static_cast<sig::arccosh_*>(&arccosh__kernel));
    m.impl("arcsinh", static_cast<sig::arcsinh*>(&arcsinh_kernel));
    m.impl("arcsinh_", static_cast<sig::arcsinh_*>(&arcsinh__kernel));
    m.impl("arctanh", static_cast<sig::arctanh*>(&arctanh_kernel));
    m.impl("arctanh_", static_cast<sig::arctanh_*>(&arctanh__kernel));
    m.impl("deg2rad", static_cast<sig::deg2rad*>(&deg2rad_kernel));
    m.impl("deg2rad_", static_cast<sig::deg2rad_*>(&deg2rad__kernel));
    m.impl("rad2deg", static_cast<sig::rad2deg*>(&rad2deg_kernel));
    m.impl("rad2deg_", static_cast<sig::rad2deg_*>(&rad2deg__kernel));
    m.impl("relu", static_cast<sig::relu*>(&relu_kernel));
    m.impl("relu_", static_cast<sig::relu_*>(&relu__kernel));
    m.impl("sigmoid", static_cast<sig::sigmoid*>(&sigmoid_kernel));
    m.impl("tanh", static_cast<sig::tanh*>(&tanh_kernel));
    m.impl("silu", static_cast<sig::silu*>(&silu_kernel));
    m.impl("swish", static_cast<sig::swish*>(&swish_kernel));
    m.impl("gelu", static_cast<sig::gelu*>(&gelu_kernel));
    m.impl("gelu_", static_cast<sig::gelu_*>(&gelu__kernel));
    // Trigonometric and hyperbolic.
    m.impl("sin", static_cast<sig::sin*>(&sin_kernel));
    m.impl("cos", static_cast<sig::cos*>(&cos_kernel));
    m.impl("tan", static_cast<sig::tan*>(&tan_kernel));
    m.impl("asin", static_cast<sig::asin*>(&asin_kernel));
    m.impl("acos", static_cast<sig::acos*>(&acos_kernel));
    m.impl("atan", static_cast<sig::atan*>(&atan_kernel));
    m.impl("sinh", static_cast<sig::sinh*>(&sinh_kernel));
    m.impl("cosh", static_cast<sig::cosh*>(&cosh_kernel));
    m.impl("asinh", static_cast<sig::asinh*>(&asinh_kernel));
    m.impl("acosh", static_cast<sig::acosh*>(&acosh_kernel));
    m.impl("atanh", static_cast<sig::atanh*>(&atanh_kernel));
    // Rounding and remaining math.
    m.impl("ceil", static_cast<sig::ceil*>(&ceil_kernel));
    m.impl("floor", static_cast<sig::floor*>(&floor_kernel));
    m.impl("round", static_cast<sig::round*>(&round_kernel));
    m.impl("trunc", static_cast<sig::trunc*>(&trunc_kernel));
    m.impl("log1p", static_cast<sig::log1p*>(&log1p_kernel));
    m.impl("log2", static_cast<sig::log2*>(&log2_kernel));
    m.impl("log10", static_cast<sig::log10*>(&log10_kernel));
    m.impl("expm1", static_cast<sig::expm1*>(&expm1_kernel));
    m.impl("sign", static_cast<sig::sign*>(&sign_kernel));
    m.impl("erf", static_cast<sig::erf*>(&erf_kernel));
    m.impl("erfc", static_cast<sig::erfc*>(&erfc_kernel));
    m.impl("sinc", static_cast<sig::sinc*>(&sinc_kernel));
    m.impl("square", static_cast<sig::square*>(&square_kernel));
    m.impl("square_", static_cast<sig::square_*>(&square__kernel));
    m.impl("lgamma", static_cast<sig::lgamma*>(&lgamma_kernel));
    m.impl("lgamma_", static_cast<sig::lgamma_*>(&lgamma__kernel));
    m.impl("digamma", static_cast<sig::digamma*>(&digamma_kernel));
    m.impl("digamma_", static_cast<sig::digamma_*>(&digamma__kernel));
    m.impl("signbit", static_cast<sig::signbit*>(&signbit_kernel));
    m.impl("exp2", static_cast<sig::exp2*>(&exp2_kernel));
    m.impl("frac", static_cast<sig::frac*>(&frac_kernel));
    m.impl("reciprocal", static_cast<sig::reciprocal*>(&reciprocal_kernel));
    m.impl("erfinv", static_cast<sig::erfinv*>(&erfinv_kernel));
    m.impl("sgn", static_cast<sig::sgn*>(&sgn_kernel));
    m.impl("ndtri", static_cast<sig::ndtri*>(&ndtri_kernel));
    m.impl("angle", static_cast<sig::angle*>(&angle_kernel));
    m.impl("sec", static_cast<sig::sec*>(&sec_kernel));
    m.impl("csc", static_cast<sig::csc*>(&csc_kernel));
    m.impl("cot", static_cast<sig::cot*>(&cot_kernel));
    m.impl("entr", static_cast<sig::entr*>(&entr_kernel));
    m.impl("ndtr", static_cast<sig::ndtr*>(&ndtr_kernel));
    // In-place forms of the same elementwise operators.
    m.impl("exp_", static_cast<sig::exp_*>(&exp__kernel));
    m.impl("log_", static_cast<sig::log_*>(&log__kernel));
    m.impl("sqrt_", static_cast<sig::sqrt_*>(&sqrt__kernel));
    m.impl("rsqrt_", static_cast<sig::rsqrt_*>(&rsqrt__kernel));
    m.impl("neg_", static_cast<sig::neg_*>(&neg__kernel));
    m.impl("abs_", static_cast<sig::abs_*>(&abs__kernel));
    m.impl("sigmoid_", static_cast<sig::sigmoid_*>(&sigmoid__kernel));
    m.impl("tanh_", static_cast<sig::tanh_*>(&tanh__kernel));
    m.impl("sin_", static_cast<sig::sin_*>(&sin__kernel));
    m.impl("cos_", static_cast<sig::cos_*>(&cos__kernel));
    m.impl("tan_", static_cast<sig::tan_*>(&tan__kernel));
    m.impl("asin_", static_cast<sig::asin_*>(&asin__kernel));
    m.impl("acos_", static_cast<sig::acos_*>(&acos__kernel));
    m.impl("atan_", static_cast<sig::atan_*>(&atan__kernel));
    m.impl("sinh_", static_cast<sig::sinh_*>(&sinh__kernel));
    m.impl("cosh_", static_cast<sig::cosh_*>(&cosh__kernel));
    m.impl("asinh_", static_cast<sig::asinh_*>(&asinh__kernel));
    m.impl("acosh_", static_cast<sig::acosh_*>(&acosh__kernel));
    m.impl("atanh_", static_cast<sig::atanh_*>(&atanh__kernel));
    m.impl("ceil_", static_cast<sig::ceil_*>(&ceil__kernel));
    m.impl("floor_", static_cast<sig::floor_*>(&floor__kernel));
    m.impl("round_", static_cast<sig::round_*>(&round__kernel));
    m.impl("trunc_", static_cast<sig::trunc_*>(&trunc__kernel));
    m.impl("log1p_", static_cast<sig::log1p_*>(&log1p__kernel));
    m.impl("log2_", static_cast<sig::log2_*>(&log2__kernel));
    m.impl("log10_", static_cast<sig::log10_*>(&log10__kernel));
    m.impl("expm1_", static_cast<sig::expm1_*>(&expm1__kernel));
    m.impl("sign_", static_cast<sig::sign_*>(&sign__kernel));
    m.impl("erf_", static_cast<sig::erf_*>(&erf__kernel));
    m.impl("erfc_", static_cast<sig::erfc_*>(&erfc__kernel));
    m.impl("sinc_", static_cast<sig::sinc_*>(&sinc__kernel));
    m.impl("exp2_", static_cast<sig::exp2_*>(&exp2__kernel));
    m.impl("frac_", static_cast<sig::frac_*>(&frac__kernel));
    m.impl("reciprocal_", static_cast<sig::reciprocal_*>(&reciprocal__kernel));
    m.impl("erfinv_", static_cast<sig::erfinv_*>(&erfinv__kernel));
    m.impl("sgn_", static_cast<sig::sgn_*>(&sgn__kernel));
    m.impl("silu_", static_cast<sig::silu_*>(&silu__kernel));
    m.impl("threshold_backward", static_cast<sig::threshold_backward*>(&threshold_backward_kernel));
    m.impl("sigmoid_backward", static_cast<sig::sigmoid_backward*>(&sigmoid_backward_kernel));
    m.impl("tanh_backward", static_cast<sig::tanh_backward*>(&tanh_backward_kernel));
    m.impl("gelu_backward", static_cast<sig::gelu_backward*>(&gelu_backward_kernel));
    m.impl("silu_backward", static_cast<sig::silu_backward*>(&silu_backward_kernel));
    m.impl("logit", static_cast<sig::logit*>(&logit_kernel));
    m.impl("logit_", static_cast<sig::logit_*>(&logit__kernel));
    m.impl("logit_backward", static_cast<sig::logit_backward*>(&logit_backward_kernel));
    m.impl("nan_to_num", static_cast<sig::nan_to_num*>(&nan_to_num_kernel));
    m.impl("nan_to_num_", static_cast<sig::nan_to_num_*>(&nan_to_num_kernel_));
}

} // namespace npu
} // namespace tensorplay
