// Elementwise arithmetic through the Ascend operator library: add, sub, mul
// and div with broadcasting, their in-place forms, the scalar forms and a
// tensor raised to a scalar power.  Operands the device cannot compute in
// (integers, float64, a host operand that is not a 0-d scalar) run through
// the host fallback.

#include <optional>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "Context.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

enum class BinOp { Add, Sub, Mul, Div };

// Entry points, resolved once per process.
const OpApi& pair_api(BinOp op) {
    static const OpApi add("aclnnAdd");
    static const OpApi sub("aclnnSub");
    static const OpApi mul("aclnnMul");
    static const OpApi div("aclnnDiv");
    switch (op) {
        case BinOp::Add: return add;
        case BinOp::Sub: return sub;
        case BinOp::Mul: return mul;
        default: return div;
    }
}

const OpApi& pair_inplace_api(BinOp op) {
    static const OpApi add("aclnnInplaceAdd");
    static const OpApi sub("aclnnInplaceSub");
    static const OpApi mul("aclnnInplaceMul");
    static const OpApi div("aclnnInplaceDiv");
    switch (op) {
        case BinOp::Add: return add;
        case BinOp::Sub: return sub;
        case BinOp::Mul: return mul;
        default: return div;
    }
}

const OpApi& scalar_api(BinOp op) {
    static const OpApi adds("aclnnAdds");
    static const OpApi subs("aclnnSubs");
    static const OpApi muls("aclnnMuls");
    static const OpApi divs("aclnnDivs");
    switch (op) {
        case BinOp::Add: return adds;
        case BinOp::Sub: return subs;
        case BinOp::Mul: return muls;
        default: return divs;
    }
}

const OpApi& scalar_inplace_api(BinOp op) {
    static const OpApi adds("aclnnInplaceAdds");
    static const OpApi subs("aclnnInplaceSubs");
    static const OpApi muls("aclnnInplaceMuls");
    static const OpApi divs("aclnnInplaceDivs");
    switch (op) {
        case BinOp::Add: return adds;
        case BinOp::Sub: return subs;
        case BinOp::Mul: return muls;
        default: return divs;
    }
}

bool is_host_scalar(const Tensor& t) {
    return t.device().is_cpu() && t.numel() == 1 && t.dim() == 0;
}

bool is_native_arith(DType dtype) {
    switch (dtype) {
        case DType::Float16:
        case DType::BFloat16:
        case DType::Float32:
        case DType::Float64:
        case DType::Int64:
        case DType::Int32:
        case DType::Int16:
        case DType::Int8:
        case DType::UInt8:
            return true;
        default:
            return false;
    }
}

bool can_cast_device_dtype(DType dtype) {
    aclDataType dt = ACL_DT_UNDEFINED;
    return acl_dtype_of(dtype, &dt);
}

Tensor scalar_tensor_on_device(const Scalar& value, DType dtype, int index) {
    static const OpApi fill_api("aclnnInplaceFillScalar");
    Tensor t = empty_on({}, dtype, index);
    AclArgs args;
    fill_api.run(index, args.tensor(t), args.scalar(value, dtype));
    return t;
}

void emit_pair(BinOp op, bool inplace, int index, const AclTensorRef& x, const AclTensorRef& y,
               const AclScalarRef& alpha, const AclTensorRef& out) {
    const OpApi& api = inplace ? pair_inplace_api(op) : pair_api(op);
    switch (op) {
        case BinOp::Add:
        case BinOp::Sub:
            if (inplace) {
                api.run(index, x, y, alpha);
            } else {
                api.run(index, x, y, alpha, out);
            }
            break;
        default:
            if (inplace) {
                api.run(index, x, y);
            } else {
                api.run(index, x, y, out);
            }
            break;
    }
}

void emit_scalar(BinOp op, bool inplace, int index, const AclTensorRef& x,
                 const AclScalarRef& value, const AclScalarRef& alpha, const AclTensorRef& out) {
    const OpApi& api = inplace ? scalar_inplace_api(op) : scalar_api(op);
    switch (op) {
        case BinOp::Add:
        case BinOp::Sub:
            if (inplace) {
                api.run(index, x, value, alpha);
            } else {
                api.run(index, x, value, alpha, out);
            }
            break;
        default:
            if (inplace) {
                api.run(index, x, value);
            } else {
                api.run(index, x, value, out);
            }
            break;
    }
}

// The native path; nullopt when the operands need the host.  ``out``, when
// given, receives the result in place (it must already have the result's
// shape and dtype).
std::optional<Tensor> binary(const Tensor& a, const Tensor& b, const Scalar& alpha, BinOp op,
                             const std::optional<Tensor>& out) {
    if (alpha.isComplex()) return std::nullopt;
    const bool a_device = a.device().is_privateuse1();
    const bool b_device = b.device().is_privateuse1();
    if (!(a_device || is_host_scalar(a)) || !(b_device || is_host_scalar(b))) return std::nullopt;
    if (!a_device && !b_device) return std::nullopt;
    if ((a_device && (has_negative_stride(a) || !can_cast_device_dtype(a.dtype()))) ||
        (b_device && (has_negative_stride(b) || !can_cast_device_dtype(b.dtype())))) {
        return std::nullopt;
    }
    const double alpha_d = alpha.toDouble();
    if (op == BinOp::Div && alpha_d != 1.0) return std::nullopt;
    DType dtype = binary_result_dtype(a, b);
    if (op == BinOp::Div && !isFloatingType(dtype)) {
        dtype = globalContext().defaultDType();
    }
    if (!is_native_arith(dtype)) return std::nullopt;
    if (!isFloatingType(dtype) && alpha.isFloatingPoint()) return std::nullopt;
    const std::vector<int64_t> shape = broadcast_shapes(a.sizes(), b.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const bool inplace = out.has_value();
    if (inplace) {
        if (!out->device().is_privateuse1() || out->dtype() != dtype ||
            out->sizes().vec() != shape || a.dtype() != dtype) {
            return std::nullopt;
        }
    }
    const bool both = a_device && b_device;
    const bool scalar_first = !a_device;
    static const OpApi fill_api("aclnnInplaceFillScalar");

    // Every entry point the call would need, before any allocation.
    const OpApi* primary = nullptr;
    const OpApi* secondary = nullptr;
    if (both) {
        primary = &(inplace ? pair_inplace_api(op) : pair_api(op));
    } else if (!scalar_first) {
        primary = &(inplace ? scalar_inplace_api(op) : scalar_api(op));
    } else if (op == BinOp::Div) {
        primary = &pair_api(BinOp::Div);
        secondary = &fill_api;
    } else if (op == BinOp::Mul || (op == BinOp::Add && alpha_d == 1.0)) {
        primary = &(inplace ? scalar_inplace_api(op == BinOp::Add ? BinOp::Add : BinOp::Mul)
                            : scalar_api(op == BinOp::Add ? BinOp::Add : BinOp::Mul));
    } else {
        primary = &(inplace ? scalar_inplace_api(BinOp::Mul) : scalar_api(BinOp::Mul));
        secondary = &(inplace ? scalar_inplace_api(BinOp::Add) : scalar_api(BinOp::Add));
    }
    if (!primary->valid() || (secondary != nullptr && !secondary->valid())) return std::nullopt;

    const int index = index_of((a_device ? a : b).device());
    Tensor result = inplace ? *out : empty_on(shape, dtype, index);
    if (result.numel() == 0) return result;

    // The operators write dense buffers; a strided in-place target receives
    // the result through its view afterwards.
    const bool strided_target = inplace && !result.is_contiguous();
    Tensor target = strided_target ? empty_on(shape, dtype, index) : result;
    const bool direct = inplace && !strided_target;

    AclArgs args;
    if (both) {
        const Tensor x = compute_operand(a, dtype);
        const Tensor y = compute_operand(b, dtype);
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef yr = args.tensor(y);
        const AclTensorRef tr = direct ? xr : args.tensor(target);
        emit_pair(op, direct, index, xr, yr, args.scalar(alpha, dtype), tr);
        if (direct) return result;
    } else if (!scalar_first) {
        const Scalar value = b.item();
        if (value.isComplex()) return std::nullopt;
        const Tensor x = compute_operand(a, dtype);
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef tr = direct ? xr : args.tensor(target);
        const Scalar scalar_value =
            (op == BinOp::Mul && alpha_d != 1.0) ? Scalar(alpha_d * value.toDouble()) : value;
        emit_scalar(op, direct, index, xr, args.scalar(scalar_value, dtype),
                    args.scalar(alpha, dtype), tr);
        if (direct) return result;
    } else {
        const Scalar value = a.item();
        if (value.isComplex()) return std::nullopt;
        const Tensor x = compute_operand(b, dtype);
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef tr = direct ? xr : args.tensor(target);
        if (op == BinOp::Div) {
            const Tensor s_dev = scalar_tensor_on_device(value, dtype, index);
            emit_pair(BinOp::Div, false, index, args.tensor(s_dev), xr,
                      args.scalar(Scalar(1), dtype), tr);
        } else if (op == BinOp::Mul) {
            const Scalar scalar_value =
                (alpha_d != 1.0) ? Scalar(alpha_d * value.toDouble()) : value;
            emit_scalar(BinOp::Mul, direct, index, xr, args.scalar(scalar_value, dtype),
                        args.scalar(alpha, dtype), tr);
        } else if (op == BinOp::Add && alpha_d == 1.0) {
            emit_scalar(BinOp::Add, direct, index, xr, args.scalar(value, dtype),
                        args.scalar(Scalar(1), dtype), tr);
        } else {
            // value + alpha * x, or value - alpha * x: scale first, add after.
            const Scalar scale = isFloatingType(dtype)
                                     ? Scalar(op == BinOp::Add ? alpha_d : -alpha_d)
                                     : Scalar(op == BinOp::Add ? alpha.to<int64_t>()
                                                               : -alpha.to<int64_t>());
            emit_scalar(BinOp::Mul, direct, index, xr, args.scalar(scale, dtype),
                        args.scalar(scale, dtype), tr);
            const AclTensorRef scaled = tr;
            emit_scalar(BinOp::Add, true, index, scaled, args.scalar(value, dtype),
                        args.scalar(Scalar(1), dtype), AclTensorRef());
        }
        if (direct) return result;
    }
    if (strided_target) strided_copy(result, target);
    return result;
}

// self (op) alpha * value, one scalar entry point per op.
std::optional<Tensor> scalar_op(const Tensor& self, const Scalar& value, const Scalar& alpha,
                                BinOp op, const std::optional<Tensor>& out) {
    if (value.isComplex() || alpha.isComplex()) return std::nullopt;
    if (!self.device().is_privateuse1() || !can_cast_device_dtype(self.dtype())) {
        return std::nullopt;
    }
    if (self.dim() > kMaxAclDims || has_negative_stride(self)) return std::nullopt;
    DType dtype = self.dtype();
    if (op == BinOp::Div && !isFloatingType(dtype)) {
        dtype = globalContext().defaultDType();
    } else if (!isFloatingType(dtype) && (value.isFloatingPoint() || alpha.isFloatingPoint())) {
        dtype = globalContext().defaultDType();
    } else if (dtype == DType::Bool && (value.isIntegral(false) || alpha.isIntegral(false))) {
        dtype = DType::Int64;
    }
    if (!is_native_arith(dtype)) return std::nullopt;
    const bool inplace = out.has_value();
    if (inplace && (!out->device().is_privateuse1() || out->dtype() != dtype ||
                    out->sizes().vec() != self.sizes().vec() || self.dtype() != dtype)) {
        return std::nullopt;
    }
    const OpApi* api = &(inplace ? scalar_inplace_api(op) : scalar_api(op));
    if (!api->valid()) return std::nullopt;

    const int index = index_of(self.device());
    Tensor result = inplace ? *out : empty_on(self.sizes().vec(), dtype, index);
    if (result.numel() == 0) return result;
    const bool strided_target = inplace && !result.is_contiguous();
    Tensor target = strided_target ? empty_on(self.sizes().vec(), dtype, index) : result;
    const bool direct = inplace && !strided_target;

    AclArgs args;
    const Tensor x = compute_operand(self, dtype);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef tr = direct ? xr : args.tensor(target);
    const double alpha_d = alpha.toDouble();
    const Scalar scalar_value =
        (op == BinOp::Mul && alpha_d != 1.0) ? Scalar(alpha_d * value.toDouble()) : value;
    emit_scalar(op, direct, index, xr, args.scalar(scalar_value, dtype),
                args.scalar(alpha, dtype), tr);
    if (direct) return result;
    if (strided_target) strided_copy(result, target);
    return result;
}

// value - alpha * self: ``aclnnRsubs`` computes exactly that in one launch,
// which is the operator torch_npu maps this call onto.  The scaling-then-
// shifting pair below stays as the fallback for a build without it.
std::optional<Tensor> rsub_scalar(const Tensor& self, const Scalar& value, const Scalar& alpha) {
    if (value.isComplex() || alpha.isComplex()) return std::nullopt;
    if (!self.device().is_privateuse1() || !can_cast_device_dtype(self.dtype())) {
        return std::nullopt;
    }
    if (self.dim() > kMaxAclDims || has_negative_stride(self)) return std::nullopt;
    DType dtype = self.dtype();
    if (!isFloatingType(dtype) && (value.isFloatingPoint() || alpha.isFloatingPoint())) {
        dtype = globalContext().defaultDType();
    }
    if (!is_native_arith(dtype)) return std::nullopt;
    static const OpApi rsub("aclnnRsubs");
    const OpApi& scale = scalar_api(BinOp::Mul);
    const OpApi& shift = scalar_inplace_api(BinOp::Add);
    if (!rsub.valid() && (!scale.valid() || !shift.valid())) return std::nullopt;

    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const Tensor x = compute_operand(self, dtype);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    if (rsub.valid()) {
        rsub.run(index, xr, args.scalar(value, dtype), args.scalar(alpha, dtype), outr);
        return out;
    }
    const Scalar neg_alpha = isFloatingType(dtype) ? Scalar(-alpha.toDouble())
                                                   : Scalar(-alpha.to<int64_t>());
    scale.run(index, xr, args.scalar(neg_alpha, dtype), outr);
    shift.run(index, outr, args.scalar(value, dtype), args.scalar(Scalar(1), dtype));
    return out;
}

Tensor add_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    // An Ascend C custom operator registered through load_custom_ops takes
    // precedence: when its entry points are resolvable it serves plain
    // elementwise addition (alpha == 1) before the toolkit operator.
    static const OpApi custom_add("aclnnAddCustom");
    if (custom_add.valid() && alpha == 1.0) {
        const DType dtype = self.dtype();
        if (self.device().is_privateuse1() && other.device().is_privateuse1() &&
            other.dtype() == dtype && (dtype == DType::Float16 || dtype == DType::Float32) &&
            !has_negative_stride(self) && !has_negative_stride(other) &&
            self.dim() <= kMaxAclDims) {
            const int index = index_of(self.device());
            const Tensor x = compute_operand(self, dtype);
            const Tensor y = compute_operand(other, dtype);
            Tensor out =
                empty_on(broadcast_shapes(x.sizes(), y.sizes()), dtype, index);
            if (out.numel() > 0) {
                AclArgs args;
                const AclTensorRef xr = args.tensor(x);
                const AclTensorRef yr = args.tensor(y);
                const AclTensorRef outr = args.tensor(out);
                // Phase one now runs synchronously inside run() (while these
                // acl descriptors are still alive), so the queued phase two
                // needs nothing from this frame.
                custom_add.run(index, xr, yr, outr);
            }
            return out;
        }
    }
    if (auto r = binary(self, other, alpha, BinOp::Add, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"add.Tensor", sig::add__Tensor>::call(self, other, alpha);
}

Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (auto r = binary(self, other, alpha, BinOp::Sub, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"sub.Tensor", sig::sub__Tensor>::call(self, other, alpha);
}

Tensor mul_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary(self, other, Scalar(1), BinOp::Mul, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"mul.Tensor", sig::mul__Tensor>::call(self, other);
}

Tensor div_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary(self, other, Scalar(1), BinOp::Div, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"div.Tensor", sig::div__Tensor>::call(self, other);
}

// The fused pointwise primitive: one multiply followed by one add, each with
// the broadcasting and promotion of the separate operators it stands for.
Tensor fused_mul_add_kernel(const Tensor& self, const Tensor& other, const Tensor& addend) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"fused_mul_add", sig::fused_mul_add>::call(self, other,
                                                                               addend);
    };
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        !addend.device().is_privateuse1()) {
        return host();
    }
    const Tensor product = self.mul(other);
    if (!product.device().is_privateuse1()) return host();
    const Tensor out = product.add(addend);
    return out.device().is_privateuse1() ? out : host();
}

Tensor fused_mul_add_scalar_kernel(const Tensor& self, const Scalar& other,
                                   const Scalar& addend) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"fused_mul_add.Scalar",
                                    sig::fused_mul_add__Scalar>::call(self, other, addend);
    };
    if (!self.device().is_privateuse1()) return host();
    const Tensor product = self.mul(other);
    if (!product.device().is_privateuse1()) return host();
    const Tensor out = product.add(addend);
    return out.device().is_privateuse1() ? out : host();
}

// -- copysign, squared difference -------------------------------------------

// A negative zero keeps its sign bit without comparing below zero, so the sign
// is probed through the reciprocal as well as the comparison; the infinity the
// reciprocal produces carries that bit.
Tensor sign_is_negative(const Tensor& t) {
    const Tensor below = t.lt(Scalar(0.0));
    const Tensor zero = t.eq(Scalar(0.0));
    const Tensor neg_zero = zero.logical_and(t.reciprocal().lt(Scalar(0.0)));
    return below.logical_or(neg_zero);
}

// The magnitude of one operand carrying the sign of the other, computed in the
// promoted width of the pair.
Tensor copysign_tensor_kernel(const Tensor& self, const Tensor& other) {
    const DType dtype = promoteTypes(self.dtype(), other.dtype());
    const bool native = self.device().is_privateuse1() && other.device().is_privateuse1() &&
                        is_native_float(dtype) && self.dim() <= kMaxAclDims &&
                        other.dim() <= kMaxAclDims && !has_negative_stride(self) &&
                        !has_negative_stride(other);
    if (!native) {
        return cpu_fallback::Kernel<"copysign.Tensor", sig::copysign__Tensor>::call(self, other);
    }
    const Tensor a = compute_operand(self, dtype);
    const Tensor b = compute_operand(other, dtype);
    const Tensor mag = a.abs();
    const Tensor out = Tensor::where(sign_is_negative(b), mag.neg(), mag);
    if (!out.device().is_privateuse1()) {
        return cpu_fallback::Kernel<"copysign.Tensor", sig::copysign__Tensor>::call(self, other);
    }
    return out;
}

// The scalar partner carries only a sign, which is known before the pass runs.
Tensor copysign_scalar_kernel(const Tensor& self, const Scalar& other) {
    const bool native = self.device().is_privateuse1() && is_native_float(self.dtype()) &&
                        self.dim() <= kMaxAclDims && !has_negative_stride(self);
    if (!native) {
        return cpu_fallback::Kernel<"copysign.Scalar", sig::copysign__Scalar>::call(self, other);
    }
    const Tensor a = compute_operand(self, promoteTypes(self.dtype(), DType::Float32));
    const Tensor mag = a.abs();
    return std::signbit(other.toDouble()) ? mag.neg() : mag;
}

Tensor& add__kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (binary(self, other, alpha, BinOp::Add, self)) return self;
    return cpu_fallback::Kernel<"add_.Tensor", sig::add___Tensor>::call(self, other, alpha);
}

Tensor& sub__kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (binary(self, other, alpha, BinOp::Sub, self)) return self;
    return cpu_fallback::Kernel<"sub_.Tensor", sig::sub___Tensor>::call(self, other, alpha);
}

Tensor& mul__kernel(Tensor& self, const Tensor& other) {
    if (binary(self, other, Scalar(1), BinOp::Mul, self)) return self;
    return cpu_fallback::Kernel<"mul_.Tensor", sig::mul___Tensor>::call(self, other);
}

Tensor& div__kernel(Tensor& self, const Tensor& other) {
    if (binary(self, other, Scalar(1), BinOp::Div, self)) return self;
    return cpu_fallback::Kernel<"div_.Tensor", sig::div___Tensor>::call(self, other);
}

Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = scalar_op(self, other, alpha, BinOp::Add, std::nullopt)) {
        return *r;
    }
    return cpu_fallback::Kernel<"add.Scalar", sig::add__Scalar>::call(self, other, alpha);
}

Tensor sub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = scalar_op(self, other, alpha, BinOp::Sub, std::nullopt)) {
        return *r;
    }
    return cpu_fallback::Kernel<"sub.Scalar", sig::sub__Scalar>::call(self, other, alpha);
}

Tensor rsub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = rsub_scalar(self, other, alpha)) return *r;
    return cpu_fallback::Kernel<"rsub.Scalar", sig::rsub__Scalar>::call(self, other, alpha);
}

Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = scalar_op(self, other, Scalar(1), BinOp::Mul, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"mul.Scalar", sig::mul__Scalar>::call(self, other);
}

Tensor div_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = scalar_op(self, other, Scalar(1), BinOp::Div, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"div.Scalar", sig::div__Scalar>::call(self, other);
}

// self ** exponent, one elementwise entry point in the operand's own type.
Tensor pow_scalar_kernel(const Tensor& self, const Scalar& exponent) {
    static const OpApi pow_api("aclnnPowTensorScalar");
    const bool native = self.device().is_privateuse1() && is_native_float(self.dtype()) &&
                        self.dim() <= kMaxAclDims && !has_negative_stride(self) && pow_api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"pow.Tensor_Scalar",
                                    sig::pow__Tensor_Scalar>::call(self, exponent);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    pow_api.run(index, xr, args.scalar(exponent, self.dtype()), outr);
    return out;
}

// -- modulo and tensor-exponent powers ---------------------------------------

// Both operands on the device, computable in a native floating type.
bool native_pair(const Tensor& a, const Tensor& b) {
    return a.device().is_privateuse1() && b.device().is_privateuse1() &&
           is_native_float(binary_result_dtype(a, b)) && a.dim() <= kMaxAclDims &&
           b.dim() <= kMaxAclDims && !has_negative_stride(a) && !has_negative_stride(b);
}

// The subtraction multiplied by itself.
Tensor squared_difference_kernel(const Tensor& self, const Tensor& other) {
    if (!native_pair(self, other)) {
        return cpu_fallback::Kernel<"squared_difference", sig::squared_difference>::call(self, other);
    }
    const Tensor d = sub_kernel(self, other, Scalar(1));
    return mul_kernel(d, d);
}

// One out-of-place launch for a two-operand elementwise operator whose
// result type follows the pair.
std::optional<Tensor> pair_result(const Tensor& a, const Tensor& b, const OpApi& api,
                                  const std::optional<Scalar>& b_scalar,
                                  const std::optional<Scalar>& a_scalar) {
    if (!api.valid()) return std::nullopt;
    DType dtype;
    std::vector<int64_t> shape;
    if (a_scalar.has_value()) {
        if (!b.device().is_privateuse1() || !is_native_float(b.dtype())) return std::nullopt;
        dtype = b.dtype();
        shape = b.sizes().vec();
    } else if (b_scalar.has_value()) {
        if (!a.device().is_privateuse1() || !is_native_float(a.dtype()) ||
            a.dim() > kMaxAclDims || has_negative_stride(a)) {
            return std::nullopt;
        }
        dtype = a.dtype();
        shape = a.sizes().vec();
    } else {
        if (!native_pair(a, b)) return std::nullopt;
        dtype = binary_result_dtype(a, b);
        shape = broadcast_shapes(a.sizes(), b.sizes());
    }
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const Tensor& anchor = a_scalar.has_value() ? b : a;
    const int index = index_of(anchor.device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    if (a_scalar.has_value()) {
        api.run(index, args.scalar(*a_scalar, dtype), args.tensor(b), outr);
    } else if (b_scalar.has_value()) {
        api.run(index, args.tensor(a), args.scalar(*b_scalar, dtype), outr);
    } else {
        api.run(index, args.tensor(compute_operand(a, dtype)),
                args.tensor(compute_operand(b, dtype)), outr);
    }
    return out;
}

bool is_rem_direct_dtype(DType dtype) {
    return is_native_float(dtype) || dtype == DType::Int32 || dtype == DType::Int64;
}

// Like pair_result, but supports integer arithmetic types too (widening narrow
// integers to Int32 for CANN remainder/fmod and casting back).
std::optional<Tensor> pair_arith_result(const Tensor& a, const Tensor& b, const OpApi& api,
                                        const std::optional<Scalar>& b_scalar,
                                        const std::optional<Scalar>& a_scalar) {
    if (!api.valid()) return std::nullopt;
    DType dtype;
    std::vector<int64_t> shape;
    if (a_scalar.has_value()) {
        if (a_scalar->isComplex() || !b.device().is_privateuse1() ||
            !is_native_arith(b.dtype()) || b.dim() > kMaxAclDims || has_negative_stride(b)) {
            return std::nullopt;
        }
        dtype = (!isFloatingType(b.dtype()) && a_scalar->isFloatingPoint())
                    ? globalContext().defaultDType()
                    : b.dtype();
        shape = b.sizes().vec();
    } else if (b_scalar.has_value()) {
        if (b_scalar->isComplex() || !a.device().is_privateuse1() ||
            !is_native_arith(a.dtype()) || a.dim() > kMaxAclDims || has_negative_stride(a)) {
            return std::nullopt;
        }
        dtype = (!isFloatingType(a.dtype()) && b_scalar->isFloatingPoint())
                    ? globalContext().defaultDType()
                    : a.dtype();
        shape = a.sizes().vec();
    } else {
        if (!a.device().is_privateuse1() || !b.device().is_privateuse1() ||
            a.dim() > kMaxAclDims || b.dim() > kMaxAclDims ||
            has_negative_stride(a) || has_negative_stride(b) ||
            !can_cast_device_dtype(a.dtype()) || !can_cast_device_dtype(b.dtype())) {
            return std::nullopt;
        }
        dtype = binary_result_dtype(a, b);
        if (!is_native_arith(dtype)) return std::nullopt;
        shape = broadcast_shapes(a.sizes(), b.sizes());
    }
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const DType calc_dtype = is_rem_direct_dtype(dtype) ? dtype : DType::Int32;
    const Tensor& anchor = a_scalar.has_value() ? b : a;
    const int index = index_of(anchor.device());
    Tensor out = empty_on(shape, calc_dtype, index);
    if (out.numel() == 0) {
        return calc_dtype == dtype ? out : empty_on(shape, dtype, index);
    }
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    if (a_scalar.has_value()) {
        api.run(index, args.scalar(*a_scalar, calc_dtype),
                args.tensor(compute_operand(b, calc_dtype)), outr);
    } else if (b_scalar.has_value()) {
        api.run(index, args.tensor(compute_operand(a, calc_dtype)),
                args.scalar(*b_scalar, calc_dtype), outr);
    } else {
        api.run(index, args.tensor(compute_operand(a, calc_dtype)),
                args.tensor(compute_operand(b, calc_dtype)), outr);
    }
    return calc_dtype == dtype ? out : cast_on_device(out, dtype);
}

Tensor fmod_tensor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnFmodTensor");
    if (auto r = pair_arith_result(self, other, api, std::nullopt, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"fmod.Tensor", sig::fmod__Tensor>::call(self, other);
}

Tensor fmod_scalar_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnFmodScalar");
    if (auto r = pair_arith_result(self, self, api, other, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"fmod.Scalar", sig::fmod__Scalar>::call(self, other);
}

Tensor& fmod__tensor_kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceFmodTensor");
    if (self.device().is_privateuse1() && other.device().is_privateuse1() &&
        is_rem_direct_dtype(self.dtype()) && can_cast_device_dtype(other.dtype()) &&
        self.is_contiguous() && self.dtype() == binary_result_dtype(self, other) &&
        self.dim() <= kMaxAclDims && other.dim() <= kMaxAclDims &&
        !has_negative_stride(self) && !has_negative_stride(other) &&
        other.sizes().vec() == self.sizes().vec() && api.valid() && self.numel() != 0) {
        AclArgs args;
        api.run(index_of(self.device()), args.tensor(self),
                args.tensor(compute_operand(other, self.dtype())));
        return self;
    }
    return cpu_fallback::Kernel<"fmod_.Tensor", sig::fmod___Tensor>::call(self, other);
}

Tensor& fmod__scalar_kernel(Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnInplaceFmodScalar");
    const bool scalar_ok =
        !other.isComplex() && (isFloatingType(self.dtype()) || !other.isFloatingPoint());
    if (self.device().is_privateuse1() && is_rem_direct_dtype(self.dtype()) && scalar_ok &&
        self.is_contiguous() && self.dim() <= kMaxAclDims && !has_negative_stride(self) &&
        api.valid() && self.numel() != 0) {
        AclArgs args;
        api.run(index_of(self.device()), args.tensor(self), args.scalar(other, self.dtype()));
        return self;
    }
    return cpu_fallback::Kernel<"fmod_.Scalar", sig::fmod___Scalar>::call(self, other);
}

// -- heaviside -----------------------------------------------------------------------------------------------------------------

// A step whose value at zero is supplied by the second operand; the two
// operands broadcast against each other like any elementwise pair.
Tensor heaviside_kernel(const Tensor& self, const Tensor& values) {
    static const OpApi api("aclnnHeaviside");
    if (auto r = pair_result(self, values, api, std::nullopt, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"heaviside", sig::heaviside>::call(self, values);
}

Tensor& heaviside__kernel(Tensor& self, const Tensor& values) {
    static const OpApi api("aclnnHeaviside");
    if (auto r = pair_result(self, values, api, std::nullopt, std::nullopt)) {
        if (r->sizes().vec() == self.sizes().vec() && r->dtype() == self.dtype()) {
            strided_copy(self, *r);
            return self;
        }
    }
    return cpu_fallback::Kernel<"heaviside_", sig::heaviside_>::call(self, values);
}

Tensor remainder_tensor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnRemainderTensorTensor");
    if (auto r = pair_arith_result(self, other, api, std::nullopt, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"remainder.Tensor", sig::remainder__Tensor>::call(self, other);
}

Tensor remainder_scalar_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnRemainderTensorScalar");
    if (auto r = pair_arith_result(self, self, api, other, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"remainder.Scalar", sig::remainder__Scalar>::call(self, other);
}

Tensor remainder_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
    static const OpApi api("aclnnRemainderScalarTensor");
    if (auto r = pair_arith_result(other, other, api, std::nullopt, self)) return *r;
    return cpu_fallback::Kernel<"remainder.Scalar_Tensor", sig::remainder__Scalar_Tensor>::call(
        self, other);
}

Tensor& remainder__tensor_kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceRemainderTensorTensor");
    if (self.device().is_privateuse1() && other.device().is_privateuse1() &&
        is_rem_direct_dtype(self.dtype()) && can_cast_device_dtype(other.dtype()) &&
        self.is_contiguous() && self.dtype() == binary_result_dtype(self, other) &&
        self.dim() <= kMaxAclDims && other.dim() <= kMaxAclDims &&
        !has_negative_stride(self) && !has_negative_stride(other) &&
        other.sizes().vec() == self.sizes().vec() && api.valid() && self.numel() != 0) {
        AclArgs args;
        api.run(index_of(self.device()), args.tensor(self),
                args.tensor(compute_operand(other, self.dtype())));
        return self;
    }
    return cpu_fallback::Kernel<"remainder_.Tensor", sig::remainder___Tensor>::call(self, other);
}

Tensor& remainder__scalar_kernel(Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnInplaceRemainderTensorScalar");
    const bool scalar_ok =
        !other.isComplex() && (isFloatingType(self.dtype()) || !other.isFloatingPoint());
    if (self.device().is_privateuse1() && is_rem_direct_dtype(self.dtype()) && scalar_ok &&
        self.is_contiguous() && self.dim() <= kMaxAclDims && !has_negative_stride(self) &&
        api.valid() && self.numel() != 0) {
        AclArgs args;
        api.run(index_of(self.device()), args.tensor(self), args.scalar(other, self.dtype()));
        return self;
    }
    return cpu_fallback::Kernel<"remainder_.Scalar", sig::remainder___Scalar>::call(self, other);
}

Tensor pow_tensor_tensor_kernel(const Tensor& self, const Tensor& exponent) {
    static const OpApi api("aclnnPowTensorTensor");
    if (auto r = pair_result(self, exponent, api, std::nullopt, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"pow.Tensor_Tensor", sig::pow__Tensor_Tensor>::call(self, exponent);
}

// A constant base raised to a tensor exponent: the exponent carries the shape
// and the result type.
Tensor pow_scalar_tensor_kernel(const Scalar& self, const Tensor& exponent) {
    static const OpApi api("aclnnPowScalarTensor");
    if (auto r = pair_result(exponent, exponent, api, std::nullopt, self)) return *r;
    return cpu_fallback::Kernel<"pow.Scalar", sig::pow__Scalar>::call(self, exponent);
}

Tensor& pow__scalar_kernel(Tensor& self, const Scalar& exponent) {
    static const OpApi api("aclnnInplacePowTensorScalar");
    if (self.device().is_privateuse1() && is_native_float(self.dtype()) && self.is_contiguous() &&
        self.dim() <= kMaxAclDims && !has_negative_stride(self) && api.valid() &&
        self.numel() != 0) {
        AclArgs args;
        api.run(index_of(self.device()), args.tensor(self), args.scalar(exponent, self.dtype()));
        return self;
    }
    return cpu_fallback::Kernel<"pow_.Scalar", sig::pow___Scalar>::call(self, exponent);
}

Tensor& pow__tensor_kernel(Tensor& self, const Tensor& exponent) {
    static const OpApi api("aclnnInplacePowTensorTensor");
    if (native_pair(self, exponent) && self.is_contiguous() &&
        self.dtype() == binary_result_dtype(self, exponent) &&
        exponent.sizes().vec() == self.sizes().vec() && api.valid() && self.numel() != 0) {
        AclArgs args;
        api.run(index_of(self.device()), args.tensor(self), args.tensor(exponent));
        return self;
    }
    return cpu_fallback::Kernel<"pow_.Tensor", sig::pow___Tensor>::call(self, exponent);
}

// The in-place exponentiation answers in the destination's own element type:
// the promoted power is computed first and copied back through the narrowing
// write, so the operands keep the promoted width of the out-of-place form.
Tensor& float_power__scalar_kernel(Tensor& self, const Scalar& exponent) {
    auto host = [&]() -> Tensor& {
        return cpu_fallback::Kernel<"float_power_.Scalar", sig::float_power___Scalar>::call(
            self, exponent);
    };
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        self.numel() == 0 || has_negative_stride(self)) {
        return host();
    }
    const Tensor powered = self.float_power(exponent);
    if (!powered.device().is_privateuse1()) return host();
    self.copy_(powered);
    return self;
}

Tensor& float_power__tensor_kernel(Tensor& self, const Tensor& exponent) {
    auto host = [&]() -> Tensor& {
        return cpu_fallback::Kernel<"float_power_.Tensor", sig::float_power___Tensor>::call(
            self, exponent);
    };
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !exponent.device().is_privateuse1() || self.numel() == 0 ||
        has_negative_stride(self) || has_negative_stride(exponent)) {
        return host();
    }
    const Tensor powered = self.float_power(exponent);
    if (!powered.device().is_privateuse1()) return host();
    self.copy_(powered);
    return self;
}

Tensor& add__scalar_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (scalar_op(self, other, alpha, BinOp::Add, self)) return self;
    return cpu_fallback::Kernel<"add_.Scalar", sig::add___Scalar>::call(self, other, alpha);
}

// self - alpha * other, written back through the same in-place entry point.
Tensor& sub__scalar_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (scalar_op(self, other, alpha, BinOp::Sub, self)) return self;
    return cpu_fallback::Kernel<"sub_.Scalar", sig::sub___Scalar>::call(self, other, alpha);
}

Tensor& mul__scalar_kernel(Tensor& self, const Scalar& other) {
    if (scalar_op(self, other, Scalar(1), BinOp::Mul, self)) return self;
    return cpu_fallback::Kernel<"mul_.Scalar", sig::mul___Scalar>::call(self, other);
}

Tensor& div__scalar_kernel(Tensor& self, const Scalar& other) {
    if (scalar_op(self, other, Scalar(1), BinOp::Div, self)) return self;
    return cpu_fallback::Kernel<"div_.Scalar", sig::div___Scalar>::call(self, other);
}


// -- comparison (eq, ne, lt, gt, ge, le) ------------------------------------

enum class CmpOp { Eq, Ne, Lt, Gt, Ge, Le };

const OpApi& cmp_tensor_api(CmpOp op) {
    static const OpApi eq("aclnnEqTensor");
    static const OpApi ne("aclnnNeTensor");
    static const OpApi lt("aclnnLtTensor");
    static const OpApi gt("aclnnGtTensor");
    static const OpApi ge("aclnnGeTensor");
    static const OpApi le("aclnnLeTensor");
    switch (op) {
        case CmpOp::Eq: return eq;
        case CmpOp::Ne: return ne;
        case CmpOp::Lt: return lt;
        case CmpOp::Gt: return gt;
        case CmpOp::Ge: return ge;
        default: return le;
    }
}

const OpApi& cmp_scalar_api(CmpOp op) {
    static const OpApi eq("aclnnEqScalar");
    static const OpApi ne("aclnnNeScalar");
    static const OpApi lt("aclnnLtScalar");
    static const OpApi gt("aclnnGtScalar");
    static const OpApi ge("aclnnGeScalar");
    static const OpApi le("aclnnLeScalar");
    switch (op) {
        case CmpOp::Eq: return eq;
        case CmpOp::Ne: return ne;
        case CmpOp::Lt: return lt;
        case CmpOp::Gt: return gt;
        case CmpOp::Ge: return ge;
        default: return le;
    }
}

bool native_compare(const Tensor& a, const Tensor& b) {
    return a.device().is_privateuse1() && b.device().is_privateuse1() &&
           a.dtype() == b.dtype() && is_native_float(a.dtype()) &&
           a.dim() <= kMaxAclDims && b.dim() <= kMaxAclDims &&
           !has_negative_stride(a) && !has_negative_stride(b);
}

Tensor compare_tensor(const Tensor& a, const Tensor& b, CmpOp op) {
    auto fallback = [&]() -> Tensor {
        switch (op) {
            case CmpOp::Eq: return cpu_fallback::Kernel<"eq.Tensor", sig::eq__Tensor>::call(a, b);
            case CmpOp::Ne: return cpu_fallback::Kernel<"ne.Tensor", sig::ne__Tensor>::call(a, b);
            case CmpOp::Lt: return cpu_fallback::Kernel<"lt.Tensor", sig::lt__Tensor>::call(a, b);
            case CmpOp::Gt: return cpu_fallback::Kernel<"gt.Tensor", sig::gt__Tensor>::call(a, b);
            case CmpOp::Ge: return cpu_fallback::Kernel<"ge.Tensor", sig::ge__Tensor>::call(a, b);
            default: return cpu_fallback::Kernel<"le.Tensor", sig::le__Tensor>::call(a, b);
        }
    };
    const bool a_dev = a.device().is_privateuse1();
    const bool b_dev = b.device().is_privateuse1();
    if (!a_dev || !b_dev || !cmp_tensor_api(op).valid() ||
        a.dim() > kMaxAclDims || b.dim() > kMaxAclDims ||
        has_negative_stride(a) || has_negative_stride(b) ||
        !can_cast_device_dtype(a.dtype()) || !can_cast_device_dtype(b.dtype())) {
        return fallback();
    }
    const DType dtype = binary_result_dtype(a, b);
    const bool dtype_ok = is_native_arith(dtype) ||
                          (dtype == DType::Bool && (op == CmpOp::Eq || op == CmpOp::Ne));
    if (!dtype_ok) return fallback();
    const std::vector<int64_t> shape = broadcast_shapes(a.sizes(), b.sizes());
    if (shape.size() > kMaxAclDims) return fallback();
    const int index = index_of(a.device());
    Tensor out = empty_on(shape, DType::Bool, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(a, dtype);
    const Tensor y = compute_operand(b, dtype);
    AclArgs args;
    const AclTensorRef ar = args.tensor(x);
    const AclTensorRef br = args.tensor(y);
    const AclTensorRef outr = args.tensor(out);
    cmp_tensor_api(op).run(index, ar, br, outr);
    return out;
}

Tensor compare_scalar(const Tensor& self, const Scalar& other, CmpOp op) {
    auto fallback = [&]() -> Tensor {
        switch (op) {
            case CmpOp::Eq: return cpu_fallback::Kernel<"eq.Scalar", sig::eq__Scalar>::call(self, other);
            case CmpOp::Ne: return cpu_fallback::Kernel<"ne.Scalar", sig::ne__Scalar>::call(self, other);
            case CmpOp::Lt: return cpu_fallback::Kernel<"lt.Scalar", sig::lt__Scalar>::call(self, other);
            case CmpOp::Gt: return cpu_fallback::Kernel<"gt.Scalar", sig::gt__Scalar>::call(self, other);
            case CmpOp::Ge: return cpu_fallback::Kernel<"ge.Scalar", sig::ge__Scalar>::call(self, other);
            default: return cpu_fallback::Kernel<"le.Scalar", sig::le__Scalar>::call(self, other);
        }
    };
    if (other.isComplex() || !self.device().is_privateuse1() ||
        !can_cast_device_dtype(self.dtype()) || self.dim() > kMaxAclDims ||
        has_negative_stride(self) || !cmp_scalar_api(op).valid()) {
        return fallback();
    }
    DType dtype = self.dtype();
    if (!isFloatingType(dtype) && other.isFloatingPoint()) {
        dtype = globalContext().defaultDType();
    }
    const bool dtype_ok = is_native_arith(dtype) ||
                          (dtype == DType::Bool && (op == CmpOp::Eq || op == CmpOp::Ne) &&
                           other.isBoolean());
    if (!dtype_ok) return fallback();
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    AclArgs args;
    const AclTensorRef sr = args.tensor(x);
    const AclScalarRef val = args.scalar(other, dtype);
    const AclTensorRef outr = args.tensor(out);
    cmp_scalar_api(op).run(index, sr, val, outr);
    return out;
}

Tensor eq_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor(self, other, CmpOp::Eq);
}
Tensor ne_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor(self, other, CmpOp::Ne);
}
Tensor lt_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor(self, other, CmpOp::Lt);
}
Tensor gt_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor(self, other, CmpOp::Gt);
}
Tensor ge_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor(self, other, CmpOp::Ge);
}
Tensor le_tensor_kernel(const Tensor& self, const Tensor& other) {
    return compare_tensor(self, other, CmpOp::Le);
}
Tensor eq_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar(self, other, CmpOp::Eq);
}
Tensor ne_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar(self, other, CmpOp::Ne);
}
Tensor lt_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar(self, other, CmpOp::Lt);
}
Tensor gt_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar(self, other, CmpOp::Gt);
}
Tensor ge_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar(self, other, CmpOp::Ge);
}
Tensor le_scalar_kernel(const Tensor& self, const Scalar& other) {
    return compare_scalar(self, other, CmpOp::Le);
}

// -- elementwise max / min --------------------------------------------------

const OpApi& maximum_api() {
    static const OpApi api("aclnnMaximum");
    return api;
}
const OpApi& minimum_api() {
    static const OpApi api("aclnnMinimum");
    return api;
}

bool native_extrema(const Tensor& a, const Tensor& b, DType& dtype) {
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1() ||
        a.dim() > kMaxAclDims || b.dim() > kMaxAclDims ||
        has_negative_stride(a) || has_negative_stride(b) ||
        !can_cast_device_dtype(a.dtype()) || !can_cast_device_dtype(b.dtype())) {
        return false;
    }
    dtype = binary_result_dtype(a, b);
    return is_native_arith(dtype) || dtype == DType::Bool;
}

Tensor maximum_kernel(const Tensor& self, const Tensor& other) {
    DType dtype = DType::Undefined;
    if (!native_extrema(self, other, dtype) || !maximum_api().valid()) {
        return cpu_fallback::Kernel<"maximum", sig::maximum>::call(self, other);
    }
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"maximum", sig::maximum>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    const Tensor y = compute_operand(other, dtype);
    AclArgs args;
    const AclTensorRef sr = args.tensor(x);
    const AclTensorRef or_ = args.tensor(y);
    const AclTensorRef outr = args.tensor(out);
    maximum_api().run(index, sr, or_, outr);
    return out;
}

Tensor minimum_kernel(const Tensor& self, const Tensor& other) {
    DType dtype = DType::Undefined;
    if (!native_extrema(self, other, dtype) || !minimum_api().valid()) {
        return cpu_fallback::Kernel<"minimum", sig::minimum>::call(self, other);
    }
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"minimum", sig::minimum>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    const Tensor y = compute_operand(other, dtype);
    AclArgs args;
    const AclTensorRef sr = args.tensor(x);
    const AclTensorRef or_ = args.tensor(y);
    const AclTensorRef outr = args.tensor(out);
    minimum_api().run(index, sr, or_, outr);
    return out;
}

// -- clamp ------------------------------------------------------------------

// A clamp reads up to two bounds; a scalar bound is handed to the operator as
// an optional scalar, a tensor bound as a broadcast operand.
bool clampable(const Tensor& t) {
    return t.device().is_privateuse1() && is_native_arith(t.dtype()) && t.dim() <= kMaxAclDims &&
           !has_negative_stride(t);
}

const OpApi& clamp_tensor_api(bool lower) {
    static const OpApi min_api("aclnnClampMinTensor");
    static const OpApi max_api("aclnnClampMaxTensor");
    return lower ? min_api : max_api;
}

DType clamp_scalar_dtype(const Tensor& self, const std::optional<Scalar>& min,
                         const std::optional<Scalar>& max) {
    DType dtype = self.dtype();
    const bool float_bound = (min.has_value() && min->isFloatingPoint()) ||
                             (max.has_value() && max->isFloatingPoint());
    if (!isFloatingType(dtype) && float_bound) {
        dtype = globalContext().defaultDType();
    }
    return dtype;
}

Tensor clamp_min_kernel(const Tensor& self, const Scalar& min) {
    static const OpApi api("aclnnClampMin");
    if (!clampable(self) || !api.valid() || min.isComplex()) {
        return cpu_fallback::Kernel<"clamp_min", sig::clamp_min>::call(self, min);
    }
    const int index = index_of(self.device());
    const DType dtype = clamp_scalar_dtype(self, min, std::nullopt);
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclScalarRef lo = args.scalar(min, dtype);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, lo, outr);
    return out;
}

Tensor clamp_max_kernel(const Tensor& self, const Scalar& max) {
    static const OpApi api("aclnnClampMax");
    if (!clampable(self) || !api.valid() || max.isComplex()) {
        return cpu_fallback::Kernel<"clamp_max", sig::clamp_max>::call(self, max);
    }
    const int index = index_of(self.device());
    const DType dtype = clamp_scalar_dtype(self, std::nullopt, max);
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclScalarRef hi = args.scalar(max, dtype);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, hi, outr);
    return out;
}

Tensor clamp_kernel(const Tensor& self, const std::optional<Scalar>& min,
                    const std::optional<Scalar>& max) {
    // Route single-bound clamps to dedicated aclnnClampMin / aclnnClampMax:
    // CANN 9.1.0 aclnnClamp caches optional-null scalar plans across calls and
    // can silently apply a max bound as a min bound after an earlier min-only call.
    if (min.has_value() && !max.has_value()) return clamp_min_kernel(self, *min);
    if (!min.has_value() && max.has_value()) return clamp_max_kernel(self, *max);
    static const OpApi api("aclnnClamp");
    if (!clampable(self) || !api.valid() ||
        (min.has_value() && min->isComplex()) || (max.has_value() && max->isComplex())) {
        return cpu_fallback::Kernel<"clamp", sig::clamp>::call(self, min, max);
    }
    if (!min.has_value() && !max.has_value()) {
        return self.clone();
    }
    const int index = index_of(self.device());
    const DType dtype = clamp_scalar_dtype(self, min, max);
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclMaybeScalarRef lo = args.maybe_scalar(min, dtype);
    const AclMaybeScalarRef hi = args.maybe_scalar(max, dtype);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, lo, hi, outr);
    return out;
}

Tensor clamp_tensor_one(const Tensor& self, const Tensor& bound, bool lower) {
    const OpApi& api = clamp_tensor_api(lower);
    if (!clampable(self) || !clampable(bound) || !api.valid()) {
        return lower ? cpu_fallback::Kernel<"clamp_min.Tensor", sig::clamp_min__Tensor>::call(
                           self, bound)
                     : cpu_fallback::Kernel<"clamp_max.Tensor", sig::clamp_max__Tensor>::call(
                           self, bound);
    }
    const DType dtype = binary_result_dtype(self, bound);
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes().vec(), bound.sizes().vec());
    if (!is_native_arith(dtype) || shape.size() > kMaxAclDims) {
        return lower ? cpu_fallback::Kernel<"clamp_min.Tensor", sig::clamp_min__Tensor>::call(
                           self, bound)
                     : cpu_fallback::Kernel<"clamp_max.Tensor", sig::clamp_max__Tensor>::call(
                           self, bound);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    const Tensor b = compute_operand(bound, dtype);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, br, outr);
    return out;
}

Tensor clamp_min_tensor_kernel(const Tensor& self, const Tensor& min) {
    return clamp_tensor_one(self, min, true);
}

Tensor clamp_max_tensor_kernel(const Tensor& self, const Tensor& max) {
    return clamp_tensor_one(self, max, false);
}

Tensor clamp_tensor_kernel(const Tensor& self, const std::optional<Tensor>& min,
                           const std::optional<Tensor>& max) {
    const bool has_min = min.has_value() && min->defined();
    const bool has_max = max.has_value() && max->defined();
    if (has_min && !has_max) return clamp_min_tensor_kernel(self, *min);
    if (!has_min && has_max) return clamp_max_tensor_kernel(self, *max);
    static const OpApi api("aclnnClampTensor");
    if (clampable(self) && !has_min && !has_max) {
        return self.clone();
    }
    const bool usable = clampable(self) && (has_min || has_max) &&
                        (!has_min || clampable(*min)) && (!has_max || clampable(*max)) &&
                        api.valid();
    if (!usable) {
        return cpu_fallback::Kernel<"clamp.Tensor", sig::clamp__Tensor>::call(self, min, max);
    }
    DType dtype = self.dtype();
    std::vector<int64_t> shape = self.sizes().vec();
    if (has_min) {
        dtype = promoteTypes(dtype, min->dtype());
        shape = broadcast_shapes(shape, min->sizes().vec());
    }
    if (has_max) {
        dtype = promoteTypes(dtype, max->dtype());
        shape = broadcast_shapes(shape, max->sizes().vec());
    }
    if (!is_native_arith(dtype) || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"clamp.Tensor", sig::clamp__Tensor>::call(self, min, max);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    const std::optional<Tensor> lo =
        has_min ? std::optional<Tensor>(compute_operand(*min, dtype)) : std::nullopt;
    const std::optional<Tensor> hi =
        has_max ? std::optional<Tensor>(compute_operand(*max, dtype)) : std::nullopt;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclMaybeTensorRef lor = args.maybe_tensor(lo);
    const AclMaybeTensorRef hir = args.maybe_tensor(hi);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, lor, hir, outr);
    return out;
}

// The gradient passes through wherever the operand was inside the bounds and
// is zero where a clamp moved it.
Tensor clamp_backward_kernel(const Tensor& grad_output, const Tensor& self,
                             const std::optional<Scalar>& min,
                             const std::optional<Scalar>& max) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"clamp_backward", sig::clamp_backward>::call(
            grad_output, self, min, max);
    };
    if (!clampable(self) || !clampable(grad_output) ||
        self.sizes().vec() != grad_output.sizes().vec() ||
        self.dtype() != grad_output.dtype()) {
        return host();
    }
    Tensor inside;
    if (min.has_value() && max.has_value()) {
        inside = self.ge(min.value()).logical_and(self.le(max.value()));
    } else if (min.has_value()) {
        inside = self.ge(min.value());
    } else if (max.has_value()) {
        inside = self.le(max.value());
    } else {
        return grad_output;
    }
    if (!inside.device().is_privateuse1()) return host();
    Tensor out = Tensor::where(inside, grad_output, Tensor::zeros_like(grad_output));
    return out.device().is_privateuse1() ? out : host();
}

Tensor& clamp_min__kernel(Tensor& self, const Scalar& min) {
    static const OpApi api("aclnnClampMin");
    if (!clampable(self) || !api.valid() || min.isComplex() ||
        clamp_scalar_dtype(self, min, std::nullopt) != self.dtype()) {
        return cpu_fallback::Kernel<"clamp_min_", sig::clamp_min_>::call(self, min);
    }
    if (self.numel() == 0) return self;
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclScalarRef lo = args.scalar(min, self.dtype());
        api.run(index_of(self.device()), selfr, lo, selfr);
        return self;
    }
    strided_copy(self, clamp_min_kernel(self, min));
    return self;
}

Tensor& clamp_max__kernel(Tensor& self, const Scalar& max) {
    static const OpApi api("aclnnInplaceClampMax");
    if (!clampable(self) || !api.valid() || max.isComplex() ||
        clamp_scalar_dtype(self, std::nullopt, max) != self.dtype()) {
        return cpu_fallback::Kernel<"clamp_max_", sig::clamp_max_>::call(self, max);
    }
    if (self.numel() == 0) return self;
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclScalarRef hi = args.scalar(max, self.dtype());
        api.run(index_of(self.device()), selfr, hi);
        return self;
    }
    strided_copy(self, clamp_max_kernel(self, max));
    return self;
}

// A writing clamp keeps its result in the operand when the operand is packed;
// otherwise the result is computed and copied back over it.
Tensor& clamp__kernel(Tensor& self, const std::optional<Scalar>& min,
                      const std::optional<Scalar>& max) {
    if (min.has_value() && !max.has_value()) return clamp_min__kernel(self, *min);
    if (!min.has_value() && max.has_value()) return clamp_max__kernel(self, *max);
    static const OpApi api("aclnnClamp");
    if (!clampable(self) || !api.valid() ||
        (min.has_value() && min->isComplex()) || (max.has_value() && max->isComplex()) ||
        clamp_scalar_dtype(self, min, max) != self.dtype()) {
        return cpu_fallback::Kernel<"clamp_", sig::clamp_>::call(self, min, max);
    }
    if (!min.has_value() && !max.has_value()) return self;
    if (self.numel() == 0) return self;
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclMaybeScalarRef lo = args.maybe_scalar(min, self.dtype());
        const AclMaybeScalarRef hi = args.maybe_scalar(max, self.dtype());
        api.run(index_of(self.device()), selfr, lo, hi, selfr);
        return self;
    }
    strided_copy(self, clamp_kernel(self, min, max));
    return self;
}

Tensor& clamp___tensor_kernel(Tensor& self, const std::optional<Tensor>& min,
                              const std::optional<Tensor>& max) {
    static const OpApi api("aclnnClampTensor");
    const bool has_min = min.has_value() && min->defined();
    const bool has_max = max.has_value() && max->defined();
    const bool usable = clampable(self) && (has_min || has_max) &&
                        (!has_min || clampable(*min)) && (!has_max || clampable(*max)) &&
                        api.valid();
    if (!usable || (!has_min && !has_max)) {
        return cpu_fallback::Kernel<"clamp_.Tensor", sig::clamp___Tensor>::call(self, min, max);
    }
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclMaybeTensorRef lor = args.maybe_tensor(min);
        const AclMaybeTensorRef hir = args.maybe_tensor(max);
        api.run(index_of(self.device()), selfr, lor, hir, selfr);
        return self;
    }
    strided_copy(self, clamp_tensor_kernel(self, min, max));
    return self;
}

Tensor& clamp_min___tensor_kernel(Tensor& self, const Tensor& min) {
    static const OpApi api("aclnnInplaceClampMinTensor");
    if (!clampable(self) || !clampable(min) || !api.valid() ||
        binary_result_dtype(self, min) != self.dtype()) {
        return cpu_fallback::Kernel<"clamp_min_.Tensor", sig::clamp_min___Tensor>::call(self, min);
    }
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef br = args.tensor(min);
        api.run(index_of(self.device()), selfr, br);
        return self;
    }
    strided_copy(self, clamp_min_tensor_kernel(self, min));
    return self;
}

Tensor& clamp_max___tensor_kernel(Tensor& self, const Tensor& max) {
    static const OpApi api("aclnnInplaceClampMaxTensor");
    if (!clampable(self) || !clampable(max) || !api.valid() ||
        binary_result_dtype(self, max) != self.dtype()) {
        return cpu_fallback::Kernel<"clamp_max_.Tensor", sig::clamp_max___Tensor>::call(self, max);
    }
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef br = args.tensor(max);
        api.run(index_of(self.device()), selfr, br);
        return self;
    }
    strided_copy(self, clamp_max_tensor_kernel(self, max));
    return self;
}

// -- logaddexp / logaddexp2 --------------------------------------------------

// ``log(exp(a) + exp(b))`` and its base-2 spelling, read elementwise.
Tensor logaddexp_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnLogAddExp");
    if (!native_compare(self, other) || !api.valid()) {
        return cpu_fallback::Kernel<"logaddexp", sig::logaddexp>::call(self, other);
    }
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes().vec(), other.sizes().vec());
    if (shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"logaddexp", sig::logaddexp>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, sr, or_, outr);
    return out;
}

Tensor logaddexp2_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnLogAddExp2");
    if (!native_compare(self, other) || !api.valid()) {
        return cpu_fallback::Kernel<"logaddexp2", sig::logaddexp2>::call(self, other);
    }
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes().vec(), other.sizes().vec());
    if (shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"logaddexp2", sig::logaddexp2>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, sr, or_, outr);
    return out;
}

// -- addr --------------------------------------------------------------------

// ``beta * self + alpha * outer(vec1, vec2)`` over a matrix operand.
bool addr_operands(const Tensor& self, const Tensor& vec1, const Tensor& vec2) {
    return self.dim() == 2 && vec1.dim() == 1 && vec2.dim() == 1 &&
           native_compare(self, vec1) && native_compare(self, vec2) &&
           vec1.sizes()[0] == self.sizes()[0] && vec2.sizes()[0] == self.sizes()[1];
}

Tensor addr_kernel(const Tensor& self, const Tensor& vec1, const Tensor& vec2,
                   const Scalar& beta, const Scalar& alpha) {
    static const OpApi api("aclnnAddr");
    if (!addr_operands(self, vec1, vec2) || !api.valid()) {
        return cpu_fallback::Kernel<"addr", sig::addr>::call(self, vec1, vec2, beta, alpha);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef vr1 = args.tensor(vec1);
    const AclTensorRef vr2 = args.tensor(vec2);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, sr, vr1, vr2, args.scalar(beta, dtype), args.scalar(alpha, dtype), outr);
    return out;
}

Tensor& addr__kernel(Tensor& self, const Tensor& vec1, const Tensor& vec2, const Scalar& beta,
                     const Scalar& alpha) {
    static const OpApi api("aclnnInplaceAddr");
    if (!addr_operands(self, vec1, vec2) || !api.valid()) {
        return cpu_fallback::Kernel<"addr_", sig::addr_>::call(self, vec1, vec2, beta, alpha);
    }
    if (self.is_contiguous()) {
        if (self.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef sr = args.tensor(self);
        const AclTensorRef vr1 = args.tensor(vec1);
        const AclTensorRef vr2 = args.tensor(vec2);
        api.run(index_of(self.device()), sr, vr1, vr2, args.scalar(beta, self.dtype()),
                args.scalar(alpha, self.dtype()));
        return self;
    }
    strided_copy(self, addr_kernel(self, vec1, vec2, beta, alpha));
    return self;
}

// -- floor_divide / atan2 / hypot -------------------------------------------

// A plain two-operand elementwise entry point (no alpha): the same dtype
// promotion and layout rules as ``binary`` above.
std::optional<Tensor> pair_op(const Tensor& a, const Tensor& b, const OpApi& api,
                              const std::optional<Tensor>& out) {
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1()) return std::nullopt;
    if (a.dim() > kMaxAclDims || b.dim() > kMaxAclDims) return std::nullopt;
    if (has_negative_stride(a) || has_negative_stride(b)) return std::nullopt;
    if (!api.valid()) return std::nullopt;
    const DType dtype = binary_result_dtype(a, b);
    if (!is_native_float(dtype)) return std::nullopt;
    const std::vector<int64_t> shape = broadcast_shapes(a.sizes(), b.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const bool inplace = out.has_value();
    if (inplace && (!out->device().is_privateuse1() || out->dtype() != dtype ||
                    out->sizes().vec() != shape)) {
        return std::nullopt;
    }
    const int index = index_of(a.device());
    Tensor result = inplace ? *out : empty_on(shape, dtype, index);
    if (result.numel() == 0) return result;
    const bool strided_target = inplace && !result.is_contiguous();
    Tensor target = strided_target ? empty_on(shape, dtype, index) : result;
    const bool direct = inplace && !strided_target;
    AclArgs args;
    const AclTensorRef ar = args.tensor(compute_operand(a, dtype));
    const AclTensorRef br = args.tensor(compute_operand(b, dtype));
    const AclTensorRef tr = direct ? ar : args.tensor(target);
    api.run(index, ar, br, tr);
    if (direct) return result;
    if (strided_target) strided_copy(result, target);
    return result;
}

// The same elementwise form written through an entry point that takes its
// destination as the first operand.  Such a call carries no separate output:
// the first argument is read and written in one pass.
std::optional<Tensor> pair_self_ref(const Tensor& a, const Tensor& b, const OpApi& api) {
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1()) return std::nullopt;
    if (a.dim() > kMaxAclDims || b.dim() > kMaxAclDims) return std::nullopt;
    if (has_negative_stride(a) || has_negative_stride(b)) return std::nullopt;
    if (!api.valid()) return std::nullopt;
    const DType dtype = binary_result_dtype(a, b);
    if (dtype != a.dtype() || !is_native_float(dtype)) return std::nullopt;
    const std::vector<int64_t> shape = broadcast_shapes(a.sizes(), b.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    if (a.sizes().vec() != shape) return std::nullopt;
    const int index = index_of(a.device());
    if (a.numel() == 0) return a;
    const Tensor b_operand = compute_operand(b, dtype);
    AclArgs args;
    const AclTensorRef br = args.tensor(b_operand);
    if (a.is_contiguous()) {
        api.run(index, args.tensor(a), br);
        return a;
    }
    // A strided destination is written through a dense buffer that lands
    // afterwards.  The buffer has to start as a copy of the operand: the
    // self-ref entry point reads its first argument.
    const Tensor target = empty_on(shape, dtype, index);
    strided_copy(target, a);
    api.run(index, args.tensor(target), br);
    strided_copy(a, target);
    return a;
}

Tensor floor_divide_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnFloorDivide");
    if (auto r = pair_op(self, other, api, std::nullopt)) return *r;
    if (self.device().is_privateuse1() && other.device().is_privateuse1() &&
        self.dim() <= kMaxAclDims && other.dim() <= kMaxAclDims &&
        !has_negative_stride(self) && !has_negative_stride(other) &&
        can_cast_device_dtype(self.dtype()) && can_cast_device_dtype(other.dtype()) &&
        api.valid()) {
        const DType dtype = binary_result_dtype(self, other);
        const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
        if (is_native_arith(dtype) && shape.size() <= kMaxAclDims) {
            const int index = index_of(self.device());
            Tensor out = empty_on(shape, dtype, index);
            if (out.numel() == 0) return out;
            AclArgs args;
            api.run(index, args.tensor(compute_operand(self, dtype)),
                    args.tensor(compute_operand(other, dtype)), args.tensor(out));
            return out;
        }
    }
    return cpu_fallback::Kernel<"floor_divide", sig::floor_divide>::call(self, other);
}

Tensor& floor_divide__kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceFloorDivide");
    if (auto r = pair_self_ref(self, other, api)) return self;
    return cpu_fallback::Kernel<"floor_divide_.Tensor",
                                sig::floor_divide___Tensor>::call(self, other);
}

Tensor floor_divide_scalar_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnFloorDivides");
    if (!other.isComplex() && self.device().is_privateuse1() &&
        can_cast_device_dtype(self.dtype()) && self.dim() <= kMaxAclDims &&
        !has_negative_stride(self) && api.valid()) {
        DType dtype = self.dtype();
        if (!isFloatingType(dtype) && other.isFloatingPoint()) {
            dtype = globalContext().defaultDType();
        }
        if (is_native_arith(dtype)) {
            const int index = index_of(self.device());
            Tensor out = empty_on(self.sizes().vec(), dtype, index);
            if (out.numel() == 0) return out;
            const Tensor x = compute_operand(self, dtype);
            AclArgs args;
            const AclTensorRef sr = args.tensor(x);
            const AclTensorRef outr = args.tensor(out);
            api.run(index, sr, args.scalar(other, dtype), outr);
            return out;
        }
    }
    return cpu_fallback::Kernel<"floor_divide.Scalar",
                                sig::floor_divide__Scalar>::call(self, other);
}

Tensor& floor_divide__scalar_kernel(Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnInplaceFloorDivides");
    if (self.device().is_privateuse1() && is_native_float(self.dtype()) &&
        self.dim() <= kMaxAclDims && !has_negative_stride(self) && self.is_contiguous() &&
        api.valid()) {
        if (self.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef sr = args.tensor(self);
        api.run(index_of(self.device()), sr, args.scalar(other, self.dtype()));
        return self;
    }
    return cpu_fallback::Kernel<"floor_divide_.Scalar",
                                sig::floor_divide___Scalar>::call(self, other);
}

Tensor atan2_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnAtan2");
    if (auto r = pair_op(self, other, api, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"atan2", sig::atan2>::call(self, other);
}

Tensor& atan2__kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceAtan2");
    if (auto r = pair_self_ref(self, other, api)) return self;
    return cpu_fallback::Kernel<"atan2_", sig::atan2_>::call(self, other);
}

// The same arctangent under the older inverse-trigonometric spelling, in the
// form that writes its answer back over the first operand.
Tensor& arctan2__kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceAtan2");
    if (auto r = pair_self_ref(self, other, api)) return self;
    return cpu_fallback::Kernel<"arctan2_", sig::arctan2_>::call(self, other);
}

std::optional<Tensor> hypot_composed(const Tensor& self, const Tensor& other) {
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        self.dim() > kMaxAclDims || other.dim() > kMaxAclDims ||
        has_negative_stride(self) || has_negative_stride(other) ||
        !can_cast_device_dtype(self.dtype()) || !can_cast_device_dtype(other.dtype())) {
        return std::nullopt;
    }
    DType dtype = binary_result_dtype(self, other);
    if (!isFloatingType(dtype)) dtype = globalContext().defaultDType();
    if (!is_native_float(dtype)) return std::nullopt;
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    if (self.numel() == 0 || other.numel() == 0) {
        return empty_on(shape, dtype, index_of(self.device()));
    }
    const Tensor x = compute_operand(self, dtype).abs();
    const Tensor y = compute_operand(other, dtype).abs();
    const Tensor mx = maximum_kernel(x, y);
    const Tensor mn = minimum_kernel(x, y);
    const Tensor safe_mx = mx.masked_fill(mx.eq(Scalar(0.0)), Scalar(1.0));
    const Tensor ratio = mn.div(safe_mx).masked_fill(mx.isinf(), Scalar(0.0));
    const Tensor sq = ratio.mul(ratio).add(Scalar(1.0), Scalar(1.0)).sqrt();
    return mx.mul(sq);
}

Tensor hypot_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnHypot");
    if (auto r = pair_op(self, other, api, std::nullopt)) return *r;
    if (auto r = hypot_composed(self, other)) return *r;
    return cpu_fallback::Kernel<"hypot", sig::hypot>::call(self, other);
}

Tensor& hypot__kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceHypot");
    if (auto r = pair_self_ref(self, other, api)) return self;
    if (self.device().is_privateuse1() && is_native_float(self.dtype())) {
        if (auto r = hypot_composed(self, other)) {
            if (r->sizes().vec() == self.sizes().vec()) {
                self.copy_(r->dtype() == self.dtype() ? *r : cast_on_device(*r, self.dtype()));
                return self;
            }
        }
    }
    return cpu_fallback::Kernel<"hypot_", sig::hypot_>::call(self, other);
}

// -- lerp --------------------------------------------------------------------

// ``self + weight * (end - self)`` has a fused entry point of its own, so the
// whole form is one launch rather than the subtract-scale-add chain the
// arithmetic path would issue.  The weight may be a constant or a broadcast
// tensor, and each has its own entry.
Tensor lerp_scalar_kernel(const Tensor& self, const Tensor& end, const Scalar& weight) {
    static const OpApi api("aclnnLerps");
    const bool native = self.device().is_privateuse1() && end.device().is_privateuse1() && api.valid() &&
                        is_native_float(self.dtype()) && self.dtype() == end.dtype();
    if (!native) {
        return cpu_fallback::Kernel<"lerp", sig::lerp>::call(self, end, weight);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes().vec(), end.sizes().vec());
    if (shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"lerp", sig::lerp>::call(self, end, weight);
    }
    Tensor out = empty_on(shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef er = args.tensor(end);
    const AclTensorRef orr = args.tensor(out);
    api.run(index, sr, er, args.scalar(weight, self.dtype()), orr);
    return out;
}

Tensor lerp_tensor_kernel(const Tensor& self, const Tensor& end, const Tensor& weight) {
    static const OpApi api("aclnnLerp");
    const DType common = binary_result_dtype(self, end);
    const bool native = self.device().is_privateuse1() && end.device().is_privateuse1() &&
                        weight.device().is_privateuse1() && api.valid() && is_native_float(common);
    if (!native) {
        return cpu_fallback::Kernel<"lerp.Tensor", sig::lerp__Tensor>::call(self, end, weight);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> shape =
        broadcast_shapes(broadcast_shapes(self.sizes().vec(), end.sizes().vec()),
                         weight.sizes().vec());
    if (shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"lerp.Tensor", sig::lerp__Tensor>::call(self, end, weight);
    }
    Tensor out = empty_on(shape, common, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    api.run(index, args.tensor(compute_operand(self, common)),
            args.tensor(compute_operand(end, common)),
            args.tensor(compute_operand(weight, common)), args.tensor(out));
    return out;
}

// The writing forms take the destination as their first operand, so the whole
// update happens in one pass over the operand.
Tensor& lerp__scalar_kernel(Tensor& self, const Tensor& end, const Scalar& weight) {
    static const OpApi api("aclnnInplaceLerps");
    static const OpApi plain("aclnnLerps");
    const bool native = api.valid() && plain.valid() && is_native_float(self.dtype()) &&
                        self.device().is_privateuse1() && end.device().is_privateuse1() &&
                        self.dtype() == end.dtype() && !has_negative_stride(self);
    if (native) {
        const std::vector<int64_t> shape = broadcast_shapes(self.sizes().vec(), end.sizes().vec());
        const bool inplace = shape == self.sizes().vec();
        const int index = index_of(self.device());
        if (inplace && self.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef er = args.tensor(end);
        const AclScalarRef w = args.scalar(weight, self.dtype());
        if (inplace && self.is_contiguous()) {
            api.run(index, args.tensor(self), er, w);
            return self;
        }
        if (inplace) {
            const Tensor target = empty_on(shape, self.dtype(), index);
            plain.run(index, args.tensor(self), er, w, args.tensor(target));
            strided_copy(self, target);
            return self;
        }
    }
    return cpu_fallback::Kernel<"lerp_.Scalar", sig::lerp___Scalar>::call(self, end, weight);
}

Tensor& lerp__tensor_kernel(Tensor& self, const Tensor& end, const Tensor& weight) {
    static const OpApi api("aclnnInplaceLerp");
    static const OpApi plain("aclnnLerp");
    const DType common = binary_result_dtype(self, end);
    const bool native = api.valid() && plain.valid() && is_native_float(common) &&
                        self.device().is_privateuse1() && end.device().is_privateuse1() &&
                        weight.device().is_privateuse1() && common == self.dtype() &&
                        !has_negative_stride(self);
    if (native) {
        const std::vector<int64_t> shape =
            broadcast_shapes(broadcast_shapes(self.sizes().vec(), end.sizes().vec()),
                             weight.sizes().vec());
        const bool inplace = shape == self.sizes().vec();
        const int index = index_of(self.device());
        if (inplace && self.numel() == 0) return self;
        if (inplace) {
            AclArgs args;
            const AclTensorRef er = args.tensor(compute_operand(end, common));
            const AclTensorRef wr = args.tensor(compute_operand(weight, common));
            if (self.is_contiguous()) {
                api.run(index, args.tensor(self), er, wr);
                return self;
            }
            const Tensor target = empty_on(shape, common, index);
            plain.run(index, args.tensor(compute_operand(self, common)), er, wr,
                      args.tensor(target));
            strided_copy(self, target);
            return self;
        }
    }
    return cpu_fallback::Kernel<"lerp_.Tensor", sig::lerp___Tensor>::call(self, end, weight);
}

// -- addcmul / addcdiv -------------------------------------------------------

// The result dtype of three operands, with the same host-scalar allowances as
// ``binary_result_dtype``.
DType combine_dtype(DType d, const Tensor& t) {
    if (t.dtype() == d) return d;
    if (t.dim() == 0) {
        const bool same_kind = isFloatingType(d) == isFloatingType(t.dtype()) &&
                               (d == DType::Bool) == (t.dtype() == DType::Bool);
        if (same_kind || (isFloatingType(d) && !isFloatingType(t.dtype()))) return d;
    }
    return promoteTypes(d, t.dtype());
}

std::optional<Tensor> triple_op(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2,
                                const Scalar& value, const OpApi& api,
                                const std::optional<Tensor>& out) {
    if (!self.device().is_privateuse1() || !tensor1.device().is_privateuse1() ||
        !tensor2.device().is_privateuse1()) {
        return std::nullopt;
    }
    if (self.dim() > kMaxAclDims || tensor1.dim() > kMaxAclDims ||
        tensor2.dim() > kMaxAclDims) {
        return std::nullopt;
    }
    if (has_negative_stride(self) || has_negative_stride(tensor1) ||
        has_negative_stride(tensor2)) {
        return std::nullopt;
    }
    if (!api.valid()) return std::nullopt;
    const DType dtype = combine_dtype(binary_result_dtype(self, tensor1), tensor2);
    if (!is_native_float(dtype)) return std::nullopt;
    const std::vector<int64_t> shape =
        broadcast_shapes(self.sizes(), tensor1.sizes(), tensor2.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const bool inplace = out.has_value();
    if (inplace && (!out->device().is_privateuse1() || out->dtype() != dtype ||
                    out->sizes().vec() != shape)) {
        return std::nullopt;
    }
    const int index = index_of(self.device());
    Tensor result = inplace ? *out : empty_on(shape, dtype, index);
    if (result.numel() == 0) return result;
    const bool strided_target = inplace && !result.is_contiguous();
    Tensor target = strided_target ? empty_on(shape, dtype, index) : result;
    const bool direct = inplace && !strided_target;
    AclArgs args;
    const AclTensorRef sr = args.tensor(compute_operand(self, dtype));
    const AclTensorRef t1r = args.tensor(compute_operand(tensor1, dtype));
    const AclTensorRef t2r = args.tensor(compute_operand(tensor2, dtype));
    const AclTensorRef tr = direct ? sr : args.tensor(target);
    api.run(index, sr, t1r, t2r, args.scalar(value, dtype), tr);
    if (direct) return result;
    if (strided_target) strided_copy(result, target);
    return result;
}

// The three-operand form of pair_self_ref: the destination is the first
// operand, so the call carries no separate output.
std::optional<Tensor> triple_self_ref(const Tensor& a, const Tensor& tensor1,
                                      const Tensor& tensor2, const Scalar& value,
                                      const OpApi& api) {
    if (!a.device().is_privateuse1() || !tensor1.device().is_privateuse1() ||
        !tensor2.device().is_privateuse1()) {
        return std::nullopt;
    }
    if (a.dim() > kMaxAclDims || tensor1.dim() > kMaxAclDims ||
        tensor2.dim() > kMaxAclDims) {
        return std::nullopt;
    }
    if (has_negative_stride(a) || has_negative_stride(tensor1) ||
        has_negative_stride(tensor2)) {
        return std::nullopt;
    }
    if (!api.valid()) return std::nullopt;
    const DType dtype = combine_dtype(binary_result_dtype(a, tensor1), tensor2);
    if (dtype != a.dtype() || !is_native_float(dtype)) return std::nullopt;
    const std::vector<int64_t> shape =
        broadcast_shapes(a.sizes(), tensor1.sizes(), tensor2.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    if (a.sizes().vec() != shape) return std::nullopt;
    const int index = index_of(a.device());
    if (a.numel() == 0) return a;
    const Tensor t1_operand = compute_operand(tensor1, dtype);
    const Tensor t2_operand = compute_operand(tensor2, dtype);
    AclArgs args;
    const AclTensorRef t1r = args.tensor(t1_operand);
    const AclTensorRef t2r = args.tensor(t2_operand);
    const AclScalarRef vr = args.scalar(value, dtype);
    if (a.is_contiguous()) {
        api.run(index, args.tensor(a), t1r, t2r, vr);
        return a;
    }
    // The operator reads its first operand, so the dense buffer starts as a
    // copy of the strided destination.
    const Tensor target = empty_on(shape, dtype, index);
    strided_copy(target, a);
    api.run(index, args.tensor(target), t1r, t2r, vr);
    strided_copy(a, target);
    return a;
}

Tensor addcmul_kernel(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2,
                      const Scalar& value) {
    static const OpApi api("aclnnAddcmul");
    if (auto r = triple_op(self, tensor1, tensor2, value, api, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"addcmul", sig::addcmul>::call(self, tensor1, tensor2, value);
}

Tensor& addcmul__kernel(Tensor& self, const Tensor& tensor1, const Tensor& tensor2,
                        const Scalar& value) {
    static const OpApi api("aclnnInplaceAddcmul");
    if (triple_self_ref(self, tensor1, tensor2, value, api)) return self;
    return cpu_fallback::Kernel<"addcmul_", sig::addcmul_>::call(self, tensor1, tensor2, value);
}

Tensor addcdiv_kernel(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2,
                      const Scalar& value) {
    static const OpApi api("aclnnAddcdiv");
    if (auto r = triple_op(self, tensor1, tensor2, value, api, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"addcdiv", sig::addcdiv>::call(self, tensor1, tensor2, value);
}

Tensor& addcdiv__kernel(Tensor& self, const Tensor& tensor1, const Tensor& tensor2,
                        const Scalar& value) {
    static const OpApi api("aclnnInplaceAddcdiv");
    if (triple_self_ref(self, tensor1, tensor2, value, api)) return self;
    return cpu_fallback::Kernel<"addcdiv_", sig::addcdiv_>::call(self, tensor1, tensor2, value);
}

// -- bitwise binary ----------------------------------------------------------

// The bitwise operators read integral and boolean elements, in the operand's
// own type.
bool bitwise_operand(const Tensor& t) {
    if (!t.device().is_privateuse1() || has_negative_stride(t)) return false;
    switch (t.dtype()) {
        case DType::UInt8:
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
        case DType::Bool:
            return true;
        default:
            return false;
    }
}

bool shift_operand(const Tensor& t) {
    return bitwise_operand(t) && t.dtype() != DType::Bool;
}

// A boolean operand combined with a non-boolean constant widens to int64,
// which the scalar entry cannot express in place; that case takes the host.
bool bitwise_scalar_type(const Tensor& self, const Scalar& other) {
    return self.dtype() != DType::Bool || other.dtype() == DType::Bool;
}

std::optional<Tensor> bitwise_tensor(const Tensor& self, const Tensor& other, const OpApi& api) {
    if (!bitwise_operand(self) || !bitwise_operand(other) || self.dtype() != other.dtype() ||
        !api.valid()) {
        return std::nullopt;
    }
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef yr = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, yr, outr);
    return out;
}

std::optional<Tensor> bitwise_scalar(const Tensor& self, const Scalar& other, const OpApi& api) {
    if (!bitwise_operand(self) || !bitwise_scalar_type(self, other) || !api.valid() ||
        self.dim() > kMaxAclDims) {
        return std::nullopt;
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(other, self.dtype()), outr);
    return out;
}

bool bitwise_tensor_inplace(Tensor& self, const Tensor& other, const OpApi& api) {
    if (!bitwise_operand(self) || !bitwise_operand(other) || self.dtype() != other.dtype() ||
        other.sizes().vec() != self.sizes().vec() || !self.is_contiguous() || !api.valid()) {
        return false;
    }
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef yr = args.tensor(other);
    api.run(index_of(self.device()), xr, yr);
    return true;
}

bool bitwise_scalar_inplace(Tensor& self, const Scalar& other, const OpApi& api) {
    if (!bitwise_operand(self) || !bitwise_scalar_type(self, other) || !self.is_contiguous() ||
        !api.valid()) {
        return false;
    }
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    api.run(index_of(self.device()), xr, args.scalar(other, self.dtype()));
    return true;
}

// ``and``, ``or`` and ``xor`` share the same five spellings.

Tensor bitwise_and_tensor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnBitwiseAndTensor");
    if (auto r = bitwise_tensor(self, other, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_and.Tensor", sig::bitwise_and__Tensor>::call(self,
                                                                                     other);
}

Tensor bitwise_and_scalar_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnBitwiseAndScalar");
    if (auto r = bitwise_scalar(self, other, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_and.Scalar", sig::bitwise_and__Scalar>::call(self,
                                                                                      other);
}

Tensor bitwise_and_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
    static const OpApi api("aclnnBitwiseAndScalar");
    if (auto r = bitwise_scalar(other, self, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_and.Scalar_Tensor",
                                sig::bitwise_and__Scalar_Tensor>::call(self, other);
}

Tensor& bitwise_and__tensor_kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceBitwiseAndTensor");
    if (bitwise_tensor_inplace(self, other, api)) return self;
    return cpu_fallback::Kernel<"bitwise_and_.Tensor", sig::bitwise_and___Tensor>::call(self,
                                                                                       other);
}

Tensor& bitwise_and__scalar_kernel(Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnInplaceBitwiseAndScalar");
    if (bitwise_scalar_inplace(self, other, api)) return self;
    return cpu_fallback::Kernel<"bitwise_and_.Scalar", sig::bitwise_and___Scalar>::call(self,
                                                                                        other);
}

Tensor bitwise_or_tensor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnBitwiseOrTensor");
    if (auto r = bitwise_tensor(self, other, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_or.Tensor", sig::bitwise_or__Tensor>::call(self, other);
}

Tensor bitwise_or_scalar_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnBitwiseOrScalar");
    if (auto r = bitwise_scalar(self, other, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_or.Scalar", sig::bitwise_or__Scalar>::call(self, other);
}

Tensor bitwise_or_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
    static const OpApi api("aclnnBitwiseOrScalar");
    if (auto r = bitwise_scalar(other, self, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_or.Scalar_Tensor",
                                sig::bitwise_or__Scalar_Tensor>::call(self, other);
}

// The ``or`` entry has a writing form of its own, so the operand is updated by
// the one launch instead of a dense result laid back over it.
Tensor& bitwise_or__tensor_kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceBitwiseOrTensor");
    if (bitwise_tensor_inplace(self, other, api)) return self;
    static const OpApi plain("aclnnBitwiseOrTensor");
    if (bitwise_operand(self) && bitwise_operand(other) && self.dtype() == other.dtype() &&
        other.sizes().vec() == self.sizes().vec() && plain.valid()) {
        const int index = index_of(self.device());
        Tensor dense = empty_on(self.sizes().vec(), self.dtype(), index);
        if (dense.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef sr = args.tensor(self);
        const AclTensorRef yr = args.tensor(other);
        const AclTensorRef dr = args.tensor(dense);
        plain.run(index, sr, yr, dr);
        strided_copy(self, dense);
        return self;
    }
    return cpu_fallback::Kernel<"bitwise_or_.Tensor", sig::bitwise_or___Tensor>::call(self,
                                                                                      other);
}

Tensor& bitwise_or__scalar_kernel(Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnInplaceBitwiseOrScalar");
    if (bitwise_scalar_inplace(self, other, api)) return self;
    static const OpApi plain("aclnnBitwiseOrScalar");
    if (bitwise_operand(self) && bitwise_scalar_type(self, other) && plain.valid()) {
        const int index = index_of(self.device());
        Tensor dense = empty_on(self.sizes().vec(), self.dtype(), index);
        if (dense.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef sr = args.tensor(self);
        const AclTensorRef dr = args.tensor(dense);
        plain.run(index, sr, args.scalar(other, self.dtype()), dr);
        strided_copy(self, dense);
        return self;
    }
    return cpu_fallback::Kernel<"bitwise_or_.Scalar", sig::bitwise_or___Scalar>::call(self,
                                                                                       other);
}

Tensor bitwise_xor_tensor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnBitwiseXorTensor");
    if (auto r = bitwise_tensor(self, other, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_xor.Tensor", sig::bitwise_xor__Tensor>::call(self,
                                                                                      other);
}

Tensor bitwise_xor_scalar_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnBitwiseXorScalar");
    if (auto r = bitwise_scalar(self, other, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_xor.Scalar", sig::bitwise_xor__Scalar>::call(self,
                                                                                      other);
}

Tensor bitwise_xor_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
    static const OpApi api("aclnnBitwiseXorScalar");
    if (auto r = bitwise_scalar(other, self, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_xor.Scalar_Tensor",
                                sig::bitwise_xor__Scalar_Tensor>::call(self, other);
}

Tensor& bitwise_xor__tensor_kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceBitwiseXorTensor");
    if (bitwise_tensor_inplace(self, other, api)) return self;
    return cpu_fallback::Kernel<"bitwise_xor_.Tensor", sig::bitwise_xor___Tensor>::call(self,
                                                                                        other);
}

Tensor& bitwise_xor__scalar_kernel(Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnInplaceBitwiseXorScalar");
    if (bitwise_scalar_inplace(self, other, api)) return self;
    return cpu_fallback::Kernel<"bitwise_xor_.Scalar", sig::bitwise_xor___Scalar>::call(self,
                                                                                        other);
}

// -- shifts -----------------------------------------------------------------

// A shift is a bitwise product by a power of two; the dense form reads both
// operands, the scalar form takes the count as an attribute.

std::optional<Tensor> shift_tensor_kernel(const Tensor& self, const Tensor& other,
                                          const OpApi& api) {
    if (!shift_operand(self) || !shift_operand(other) || self.dtype() != other.dtype() ||
        !api.valid()) {
        return std::nullopt;
    }
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef yr = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, yr, outr);
    return out;
}

std::optional<Tensor> shift_scalar_kernel(const Tensor& self, const Scalar& other,
                                          const OpApi& scalar_api, const OpApi& tensor_api) {
    if (!shift_operand(self) || other.isComplex() || self.dim() > kMaxAclDims) {
        return std::nullopt;
    }
    const int index = index_of(self.device());
    if (scalar_api.valid()) {
        Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
        if (out.numel() == 0) return out;
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        const AclTensorRef outr = args.tensor(out);
        scalar_api.run(index, xr, args.scalar(other, self.dtype()), outr);
        return out;
    }
    static const OpApi fill_api("aclnnInplaceFillScalar");
    if (tensor_api.valid() && fill_api.valid()) {
        Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
        if (out.numel() == 0) return out;
        const Tensor shift_dev = scalar_tensor_on_device(other, self.dtype(), index);
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        const AclTensorRef sr = args.tensor(shift_dev);
        const AclTensorRef outr = args.tensor(out);
        tensor_api.run(index, xr, sr, outr);
        return out;
    }
    return std::nullopt;
}

bool shift_scalar_inplace_native(Tensor& self, const Scalar& other, const OpApi& scalar_api,
                                 const OpApi& tensor_api) {
    if (!shift_operand(self) || other.isComplex() || !self.is_contiguous() ||
        self.dim() > kMaxAclDims) {
        return false;
    }
    const int index = index_of(self.device());
    if (self.numel() == 0) return true;
    if (scalar_api.valid()) {
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        scalar_api.run(index, xr, args.scalar(other, self.dtype()), xr);
        return true;
    }
    static const OpApi fill_api("aclnnInplaceFillScalar");
    if (tensor_api.valid() && fill_api.valid()) {
        const Tensor shift_dev = scalar_tensor_on_device(other, self.dtype(), index);
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        const AclTensorRef sr = args.tensor(shift_dev);
        tensor_api.run(index, xr, sr, xr);
        return true;
    }
    return false;
}

Tensor bitwise_left_shift_tensor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnLeftShift");
    if (auto r = shift_tensor_kernel(self, other, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_left_shift.Tensor",
                                sig::bitwise_left_shift__Tensor>::call(self, other);
}

Tensor bitwise_left_shift_scalar_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi scalar_api("aclnnLeftShifts");
    static const OpApi tensor_api("aclnnLeftShift");
    if (auto r = shift_scalar_kernel(self, other, scalar_api, tensor_api)) return *r;
    return cpu_fallback::Kernel<"bitwise_left_shift.Tensor_Scalar",
                                sig::bitwise_left_shift__Tensor_Scalar>::call(self, other);
}

Tensor& bitwise_left_shift__tensor_kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnLeftShift");
    if (shift_operand(self) && shift_operand(other) && self.dtype() == other.dtype() &&
        other.sizes().vec() == self.sizes().vec() && self.is_contiguous() && api.valid()) {
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        const AclTensorRef yr = args.tensor(other);
        api.run(index_of(self.device()), xr, yr, xr);
        return self;
    }
    return cpu_fallback::Kernel<"bitwise_left_shift_.Tensor",
                                sig::bitwise_left_shift___Tensor>::call(self, other);
}

Tensor& bitwise_left_shift__scalar_kernel(Tensor& self, const Scalar& other) {
    static const OpApi scalar_api("aclnnLeftShifts");
    static const OpApi tensor_api("aclnnLeftShift");
    if (shift_scalar_inplace_native(self, other, scalar_api, tensor_api)) return self;
    return cpu_fallback::Kernel<"bitwise_left_shift_.Tensor_Scalar",
                                sig::bitwise_left_shift___Tensor_Scalar>::call(self, other);
}

Tensor bitwise_right_shift_tensor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnRightShift");
    if (auto r = shift_tensor_kernel(self, other, api)) return *r;
    return cpu_fallback::Kernel<"bitwise_right_shift.Tensor",
                                sig::bitwise_right_shift__Tensor>::call(self, other);
}

Tensor bitwise_right_shift_scalar_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi scalar_api("aclnnRightShifts");
    static const OpApi tensor_api("aclnnRightShift");
    if (auto r = shift_scalar_kernel(self, other, scalar_api, tensor_api)) return *r;
    return cpu_fallback::Kernel<"bitwise_right_shift.Tensor_Scalar",
                                sig::bitwise_right_shift__Tensor_Scalar>::call(self, other);
}

Tensor& bitwise_right_shift__tensor_kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnRightShift");
    if (shift_operand(self) && shift_operand(other) && self.dtype() == other.dtype() &&
        other.sizes().vec() == self.sizes().vec() && self.is_contiguous() && api.valid()) {
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        const AclTensorRef yr = args.tensor(other);
        api.run(index_of(self.device()), xr, yr, xr);
        return self;
    }
    return cpu_fallback::Kernel<"bitwise_right_shift_.Tensor",
                                sig::bitwise_right_shift___Tensor>::call(self, other);
}

Tensor& bitwise_right_shift__scalar_kernel(Tensor& self, const Scalar& other) {
    static const OpApi scalar_api("aclnnRightShifts");
    static const OpApi tensor_api("aclnnRightShift");
    if (shift_scalar_inplace_native(self, other, scalar_api, tensor_api)) return self;
    return cpu_fallback::Kernel<"bitwise_right_shift_.Tensor_Scalar",
                                sig::bitwise_right_shift___Tensor_Scalar>::call(self, other);
}

// The folding max/min that yields to the other operand when one side is not a
// number: a mask of the not-a-number side and of the ordering side selects
// which operand survives.
std::optional<Tensor> nan_aware_extreme(const Tensor& self, const Tensor& other,
                                        bool want_max) {
    if (!native_compare(self, other)) return std::nullopt;
    static const OpApi ne_api("aclnnNeTensor");
    static const OpApi lt_api("aclnnLtTensor");
    static const OpApi or_api("aclnnLogicalOr");
    static const OpApi where_api("aclnnSWhere");
    if (!ne_api.valid() || !lt_api.valid() || !or_api.valid() || !where_api.valid()) {
        return std::nullopt;
    }
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const int index = index_of(self.device());
    Tensor nan_other = empty_on(shape, DType::Bool, index);
    if (nan_other.numel() == 0) return std::nullopt;
    Tensor take_self = empty_on(shape, DType::Bool, index);
    Tensor mask = empty_on(shape, DType::Bool, index);
    Tensor out = empty_on(shape, self.dtype(), index);
    AclArgs args;
    // A value unequal to itself is not a number.
    ne_api.run(index, args.tensor(other), args.tensor(other), args.tensor(nan_other));
    if (want_max) {
        lt_api.run(index, args.tensor(other), args.tensor(self), args.tensor(take_self));
    } else {
        lt_api.run(index, args.tensor(self), args.tensor(other), args.tensor(take_self));
    }
    or_api.run(index, args.tensor(nan_other), args.tensor(take_self), args.tensor(mask));
    where_api.run(index, args.tensor(mask), args.tensor(self), args.tensor(other),
                  args.tensor(out));
    return out;
}

Tensor fmax_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = nan_aware_extreme(self, other, true)) return *r;
    return cpu_fallback::Kernel<"fmax", sig::fmax>::call(self, other);
}

Tensor fmin_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = nan_aware_extreme(self, other, false)) return *r;
    return cpu_fallback::Kernel<"fmin", sig::fmin>::call(self, other);
}
// -- legacy spellings of the arithmetic operators ----------------------------

// ``multiply`` and ``subtract`` name the same arithmetic as ``mul`` and ``sub``,
// including the scale factor ``subtract`` carries.
Tensor multiply_tensor_kernel(const Tensor& self, const Tensor& other) {
    return mul_kernel(self, other);
}

Tensor multiply_scalar_kernel(const Tensor& self, const Scalar& other) {
    return mul_scalar_kernel(self, other);
}

Tensor& multiply__tensor_kernel(Tensor& self, const Tensor& other) {
    return mul__kernel(self, other);
}

Tensor& multiply__scalar_kernel(Tensor& self, const Scalar& other) {
    return mul__scalar_kernel(self, other);
}

Tensor subtract_tensor_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    return sub_kernel(self, other, alpha);
}

Tensor subtract_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    return sub_scalar_kernel(self, other, alpha);
}

Tensor& subtract__tensor_kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    return sub__kernel(self, other, alpha);
}

Tensor& subtract__scalar_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    return sub__scalar_kernel(self, other, alpha);
}

// ``divide`` and ``true_divide`` always produce a fractional result, which
// ``div`` now computes on device for both floating and integral operands.
bool true_division_operands(const Tensor& self, const Tensor& other) {
    return (self.device().is_privateuse1() || is_host_scalar(self)) &&
           (other.device().is_privateuse1() || is_host_scalar(other)) &&
           (self.device().is_privateuse1() || other.device().is_privateuse1());
}

Tensor divide_tensor_kernel(const Tensor& self, const Tensor& other) {
    if (true_division_operands(self, other)) return div_kernel(self, other);
    return cpu_fallback::Kernel<"divide.Tensor", sig::divide__Tensor>::call(self, other);
}

Tensor divide_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (self.device().is_privateuse1() && can_cast_device_dtype(self.dtype())) {
        return div_scalar_kernel(self, other);
    }
    return cpu_fallback::Kernel<"divide.Scalar", sig::divide__Scalar>::call(self, other);
}

Tensor& divide__tensor_kernel(Tensor& self, const Tensor& other) {
    if (true_division_operands(self, other)) return div__kernel(self, other);
    return cpu_fallback::Kernel<"divide_.Tensor", sig::divide___Tensor>::call(self, other);
}

Tensor& divide__scalar_kernel(Tensor& self, const Scalar& other) {
    if (self.device().is_privateuse1() && is_native_float(self.dtype())) {
        return div__scalar_kernel(self, other);
    }
    return cpu_fallback::Kernel<"divide_.Scalar", sig::divide___Scalar>::call(self, other);
}

Tensor true_divide_tensor_kernel(const Tensor& self, const Tensor& other) {
    if (true_division_operands(self, other)) return div_kernel(self, other);
    return cpu_fallback::Kernel<"true_divide.Tensor", sig::true_divide__Tensor>::call(self, other);
}

Tensor true_divide_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (self.device().is_privateuse1() && can_cast_device_dtype(self.dtype())) {
        return div_scalar_kernel(self, other);
    }
    return cpu_fallback::Kernel<"true_divide.Scalar", sig::true_divide__Scalar>::call(self, other);
}

Tensor& true_divide__tensor_kernel(Tensor& self, const Tensor& other) {
    if (true_division_operands(self, other)) return div__kernel(self, other);
    return cpu_fallback::Kernel<"true_divide_.Tensor", sig::true_divide___Tensor>::call(self,
                                                                                      other);
}

Tensor& true_divide__scalar_kernel(Tensor& self, const Scalar& other) {
    if (self.device().is_privateuse1() && is_native_float(self.dtype())) {
        return div__scalar_kernel(self, other);
    }
    return cpu_fallback::Kernel<"true_divide_.Scalar", sig::true_divide___Scalar>::call(self,
                                                                                      other);
}

// -- xlog1py -------------------------------------------------------------------

// ``x * log1p(y)``, with the product that keeps a zero multiplier at zero
// even where the logarithm leaves the finite range.
Tensor xlog1py_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnXlog1py");
    if (auto result = pair_op(self, other, api, std::nullopt)) return *result;
    return cpu_fallback::Kernel<"xlog1py", sig::xlog1py>::call(self, other);
}

// ``x * log(y)``, with the product that keeps a zero multiplier at zero even
// where the logarithm leaves the finite range.
Tensor xlogy_tensor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnXLogYTensor");
    if (auto result = pair_op(self, other, api, std::nullopt)) return *result;
    return cpu_fallback::Kernel<"xlogy", sig::xlogy>::call(self, other);
}

Tensor xlogy_scalar_self_kernel(const Scalar& self, const Tensor& other) {
    static const OpApi api("aclnnXLogYScalarSelf");
    if (!other.device().is_privateuse1() || !is_native_float(other.dtype()) ||
        other.dim() > kMaxAclDims || !api.valid()) {
        return cpu_fallback::Kernel<"xlogy.Scalar_Self", sig::xlogy__Scalar_Self>::call(self,
                                                                                         other);
    }
    const int index = index_of(other.device());
    const DType dtype = other.dtype();
    const Tensor y = compute_operand(other, dtype);
    Tensor out = empty_on(other.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef yr = args.tensor(y);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, args.scalar(self, dtype), yr, outr);
    return out;
}

Tensor xlogy_scalar_other_kernel(const Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnXLogYScalarOther");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        self.dim() > kMaxAclDims || !api.valid()) {
        return cpu_fallback::Kernel<"xlogy.Scalar_Other", sig::xlogy__Scalar_Other>::call(
            self, other);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const Tensor x = compute_operand(self, dtype);
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(other, dtype), outr);
    return out;
}

Tensor& xlogy__tensor_kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceXLogYTensor");
    if (auto result = pair_self_ref(self, other, api)) return self;
    return cpu_fallback::Kernel<"xlogy_.Tensor", sig::xlogy___Tensor>::call(self, other);
}

Tensor& xlogy__scalar_other_kernel(Tensor& self, const Scalar& other) {
    static const OpApi api("aclnnInplaceXLogYScalarOther");
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        self.dim() > kMaxAclDims || !self.is_contiguous() || !api.valid()) {
        return cpu_fallback::Kernel<"xlogy_.Scalar_Other", sig::xlogy___Scalar_Other>::call(
            self, other);
    }
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    api.run(index_of(self.device()), sr, args.scalar(other, self.dtype()));
    return self;
}

// -- reversed subtraction and the division rounding modes ---------------------

// ``rsub`` is the subtraction whose left operand is the second argument;
// handing the operands to ``sub`` in the other order is that whole operation.
Tensor rsub_tensor_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    return sub_kernel(other, self, alpha);
}

// Truncation done as one unary pass; every caller reaches it with a device
// operand in the wide floating type.
bool truncation_available() {
    static const OpApi api("aclnnTrunc");
    return api.valid();
}

Tensor truncate_on_device(const Tensor& t) {
    static const OpApi api("aclnnTrunc");
    const int index = index_of(t.device());
    Tensor out = empty_on(t.sizes().vec(), t.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef tr = args.tensor(t);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, tr, outr);
    return out;
}

bool rounding_mode_device(const Tensor& self, const Tensor& other) {
    return self.device().is_privateuse1() && other.device().is_privateuse1() &&
           is_native_float(self.dtype()) && is_native_float(other.dtype());
}

// A quotient truncated in the wide type and cast down once, so a reduced
// precision operand does not round the quotient twice.
Tensor trunc_quotient(const Tensor& quotient, DType result) {
    if (!quotient.device().is_privateuse1()) return quotient;
    Tensor dropped = truncate_on_device(quotient);
    return dropped.dtype() == result ? dropped : cast_on_device(dropped, result);
}

std::optional<Tensor> div_mod_tensor_native(const Tensor& self, const Tensor& other, int mode) {
    static const OpApi api("aclnnDivMod");
    const bool a_dev = self.device().is_privateuse1();
    const bool b_dev = other.device().is_privateuse1();
    if (!(a_dev || is_host_scalar(self)) || !(b_dev || is_host_scalar(other))) {
        return std::nullopt;
    }
    if (!a_dev && !b_dev) return std::nullopt;
    if ((a_dev && (self.dim() > kMaxAclDims || has_negative_stride(self) ||
                   !can_cast_device_dtype(self.dtype()))) ||
        (b_dev && (other.dim() > kMaxAclDims || has_negative_stride(other) ||
                   !can_cast_device_dtype(other.dtype())))) {
        return std::nullopt;
    }
    if (!api.valid()) return std::nullopt;
    const DType dtype = binary_result_dtype(self, other);
    if (!is_native_arith(dtype)) return std::nullopt;
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.size() > kMaxAclDims) return std::nullopt;
    const int index = index_of((a_dev ? self : other).device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = a_dev ? compute_operand(self, dtype)
                           : scalar_tensor_on_device(self.item(), dtype, index);
    const Tensor y = b_dev ? compute_operand(other, dtype)
                           : scalar_tensor_on_device(other.item(), dtype, index);
    AclArgs args;
    api.run(index, args.tensor(x), args.tensor(y), mode, args.tensor(out));
    return out;
}

std::optional<Tensor> div_mod_scalar_native(const Tensor& self, const Scalar& other, int mode) {
    static const OpApi api("aclnnDivMods");
    if (other.isComplex() || !self.device().is_privateuse1() ||
        !can_cast_device_dtype(self.dtype()) || self.dim() > kMaxAclDims ||
        has_negative_stride(self) || !api.valid()) {
        return std::nullopt;
    }
    DType dtype = self.dtype();
    if (!isFloatingType(dtype) && other.isFloatingPoint()) {
        dtype = globalContext().defaultDType();
    } else if (dtype == DType::Bool && other.isIntegral(false)) {
        dtype = DType::Int64;
    }
    if (!is_native_arith(dtype)) return std::nullopt;
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    const Tensor x = compute_operand(self, dtype);
    AclArgs args;
    api.run(index, args.tensor(x), args.scalar(other, dtype), mode, args.tensor(out));
    return out;
}

Tensor div_tensor_mode_kernel(const Tensor& self, const Tensor& other,
                              const std::optional<std::string>& rounding_mode) {
    if (!rounding_mode.has_value()) return div_kernel(self, other);
    if (*rounding_mode == "floor") {
        if (auto r = div_mod_tensor_native(self, other, /*mode=*/2)) return *r;
    } else if (*rounding_mode == "trunc") {
        if (auto r = div_mod_tensor_native(self, other, /*mode=*/1)) return *r;
        if (rounding_mode_device(self, other) && truncation_available() &&
            self.dim() <= kMaxAclDims && other.dim() <= kMaxAclDims) {
            Tensor quotient = div_kernel(compute_operand(self, DType::Float32),
                                         compute_operand(other, DType::Float32));
            if (quotient.device().is_privateuse1()) {
                return trunc_quotient(quotient, binary_result_dtype(self, other));
            }
        }
    }
    return cpu_fallback::Kernel<"div.Tensor_mode", sig::div__Tensor_mode>::call(self, other,
                                                                                  rounding_mode);
}

Tensor div_scalar_mode_kernel(const Tensor& self, const Scalar& other,
                              const std::optional<std::string>& rounding_mode) {
    if (!rounding_mode.has_value()) return div_scalar_kernel(self, other);
    if (*rounding_mode == "floor") {
        if (auto r = div_mod_scalar_native(self, other, /*mode=*/2)) return *r;
    } else if (*rounding_mode == "trunc") {
        if (auto r = div_mod_scalar_native(self, other, /*mode=*/1)) return *r;
        const bool device = self.device().is_privateuse1() && is_native_float(self.dtype());
        if (device && truncation_available()) {
            Tensor quotient = div_scalar_kernel(compute_operand(self, DType::Float32), other);
            if (quotient.device().is_privateuse1()) {
                return trunc_quotient(quotient, self.dtype());
            }
        }
    }
    return cpu_fallback::Kernel<"div.Scalar_mode", sig::div__Scalar_mode>::call(self, other,
                                                                                  rounding_mode);
}

// -- shifts of a scalar by a tensor -------------------------------------------

// Shifting a scalar by a tensor asks for one value per shift amount, which no
// pairwise entry point offers: the scalar would have to be materialised as a
// full tensor first.  The host answers these two directly.
Tensor bitwise_left_shift_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
    return cpu_fallback::Kernel<"bitwise_left_shift.Scalar_Tensor",
                                sig::bitwise_left_shift__Scalar_Tensor>::call(self, other);
}

Tensor bitwise_right_shift_scalar_tensor_kernel(const Scalar& self, const Tensor& other) {
    return cpu_fallback::Kernel<"bitwise_right_shift.Scalar_Tensor",
                                sig::bitwise_right_shift__Scalar_Tensor>::call(self, other);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUBinaryKernels) {
    m.impl("add.Tensor", static_cast<sig::add__Tensor*>(&add_kernel));
    m.impl("sub.Tensor", static_cast<sig::sub__Tensor*>(&sub_kernel));
    m.impl("subtract.Tensor", static_cast<sig::subtract__Tensor*>(&subtract_tensor_kernel));
    m.impl("subtract.Scalar", static_cast<sig::subtract__Scalar*>(&subtract_scalar_kernel));
    m.impl("subtract_.Tensor", static_cast<sig::subtract___Tensor*>(&subtract__tensor_kernel));
    m.impl("subtract_.Scalar", static_cast<sig::subtract___Scalar*>(&subtract__scalar_kernel));
    m.impl("mul.Tensor", static_cast<sig::mul__Tensor*>(&mul_kernel));
    m.impl("multiply.Tensor", static_cast<sig::multiply__Tensor*>(&multiply_tensor_kernel));
    m.impl("multiply.Scalar", static_cast<sig::multiply__Scalar*>(&multiply_scalar_kernel));
    m.impl("multiply_.Tensor", static_cast<sig::multiply___Tensor*>(&multiply__tensor_kernel));
    m.impl("multiply_.Scalar", static_cast<sig::multiply___Scalar*>(&multiply__scalar_kernel));
    m.impl("divide.Tensor", static_cast<sig::divide__Tensor*>(&divide_tensor_kernel));
    m.impl("divide.Scalar", static_cast<sig::divide__Scalar*>(&divide_scalar_kernel));
    m.impl("divide_.Tensor", static_cast<sig::divide___Tensor*>(&divide__tensor_kernel));
    m.impl("divide_.Scalar", static_cast<sig::divide___Scalar*>(&divide__scalar_kernel));
    m.impl("true_divide.Tensor", static_cast<sig::true_divide__Tensor*>(&true_divide_tensor_kernel));
    m.impl("true_divide.Scalar", static_cast<sig::true_divide__Scalar*>(&true_divide_scalar_kernel));
    m.impl("true_divide_.Tensor",
           static_cast<sig::true_divide___Tensor*>(&true_divide__tensor_kernel));
    m.impl("true_divide_.Scalar",
           static_cast<sig::true_divide___Scalar*>(&true_divide__scalar_kernel));
    m.impl("div.Tensor", static_cast<sig::div__Tensor*>(&div_kernel));
    m.impl("add_.Tensor", static_cast<sig::add___Tensor*>(&add__kernel));
    m.impl("sub_.Tensor", static_cast<sig::sub___Tensor*>(&sub__kernel));
    m.impl("mul_.Tensor", static_cast<sig::mul___Tensor*>(&mul__kernel));
    m.impl("div_.Tensor", static_cast<sig::div___Tensor*>(&div__kernel));
    m.impl("add.Scalar", static_cast<sig::add__Scalar*>(&add_scalar_kernel));
    m.impl("sub.Scalar", static_cast<sig::sub__Scalar*>(&sub_scalar_kernel));
    m.impl("rsub.Scalar", static_cast<sig::rsub__Scalar*>(&rsub_scalar_kernel));
    m.impl("rsub.Tensor", static_cast<sig::rsub__Tensor*>(&rsub_tensor_kernel));
    m.impl("div.Tensor_mode", static_cast<sig::div__Tensor_mode*>(&div_tensor_mode_kernel));
    m.impl("div.Scalar_mode", static_cast<sig::div__Scalar_mode*>(&div_scalar_mode_kernel));
    m.impl("divide.Tensor_mode",
           static_cast<sig::divide__Tensor_mode*>(&div_tensor_mode_kernel));
    m.impl("divide.Scalar_mode",
           static_cast<sig::divide__Scalar_mode*>(&div_scalar_mode_kernel));
    m.impl("mul.Scalar", static_cast<sig::mul__Scalar*>(&mul_scalar_kernel));
    m.impl("div.Scalar", static_cast<sig::div__Scalar*>(&div_scalar_kernel));
    m.impl("add_.Scalar", static_cast<sig::add___Scalar*>(&add__scalar_kernel));
    m.impl("sub_.Scalar", static_cast<sig::sub___Scalar*>(&sub__scalar_kernel));
    m.impl("fmod.Tensor", static_cast<sig::fmod__Tensor*>(&fmod_tensor_kernel));
    m.impl("fmod.Scalar", static_cast<sig::fmod__Scalar*>(&fmod_scalar_kernel));
    m.impl("fmod_.Tensor", static_cast<sig::fmod___Tensor*>(&fmod__tensor_kernel));
    m.impl("fmod_.Scalar", static_cast<sig::fmod___Scalar*>(&fmod__scalar_kernel));
    m.impl("remainder.Tensor", static_cast<sig::remainder__Tensor*>(&remainder_tensor_kernel));
    m.impl("heaviside", static_cast<sig::heaviside*>(&heaviside_kernel));
    m.impl("heaviside_", static_cast<sig::heaviside_*>(&heaviside__kernel));
    m.impl("remainder.Scalar", static_cast<sig::remainder__Scalar*>(&remainder_scalar_kernel));
    m.impl("remainder.Scalar_Tensor",
           static_cast<sig::remainder__Scalar_Tensor*>(&remainder_scalar_tensor_kernel));
    m.impl("remainder_.Tensor", static_cast<sig::remainder___Tensor*>(&remainder__tensor_kernel));
    m.impl("remainder_.Scalar", static_cast<sig::remainder___Scalar*>(&remainder__scalar_kernel));
    m.impl("pow.Tensor_Tensor", static_cast<sig::pow__Tensor_Tensor*>(&pow_tensor_tensor_kernel));
    m.impl("pow.Scalar", static_cast<sig::pow__Scalar*>(&pow_scalar_tensor_kernel));
    m.impl("pow_.Scalar", static_cast<sig::pow___Scalar*>(&pow__scalar_kernel));
    m.impl("pow_.Tensor", static_cast<sig::pow___Tensor*>(&pow__tensor_kernel));
    m.impl("float_power_.Scalar",
           static_cast<sig::float_power___Scalar*>(&float_power__scalar_kernel));
    m.impl("float_power_.Tensor",
           static_cast<sig::float_power___Tensor*>(&float_power__tensor_kernel));
    m.impl("fused_mul_add", static_cast<sig::fused_mul_add*>(&fused_mul_add_kernel));
    m.impl("fused_mul_add.Scalar",
           static_cast<sig::fused_mul_add__Scalar*>(&fused_mul_add_scalar_kernel));
    m.impl("greater", static_cast<sig::greater*>(&gt_tensor_kernel));
    m.impl("greater.Tensor", static_cast<sig::greater__Tensor*>(&gt_tensor_kernel));
    m.impl("greater.Scalar", static_cast<sig::greater__Scalar*>(&gt_scalar_kernel));
    m.impl("less", static_cast<sig::less*>(&lt_tensor_kernel));
    m.impl("less.Tensor", static_cast<sig::less__Tensor*>(&lt_tensor_kernel));
    m.impl("less.Scalar", static_cast<sig::less__Scalar*>(&lt_scalar_kernel));
    m.impl("greater_equal", static_cast<sig::greater_equal*>(&ge_tensor_kernel));
    m.impl("greater_equal.Tensor", static_cast<sig::greater_equal__Tensor*>(&ge_tensor_kernel));
    m.impl("greater_equal.Scalar", static_cast<sig::greater_equal__Scalar*>(&ge_scalar_kernel));
    m.impl("less_equal", static_cast<sig::less_equal*>(&le_tensor_kernel));
    m.impl("less_equal.Tensor", static_cast<sig::less_equal__Tensor*>(&le_tensor_kernel));
    m.impl("less_equal.Scalar", static_cast<sig::less_equal__Scalar*>(&le_scalar_kernel));
    m.impl("not_equal", static_cast<sig::not_equal*>(&ne_tensor_kernel));
    m.impl("not_equal.Tensor", static_cast<sig::not_equal__Tensor*>(&ne_tensor_kernel));
    m.impl("not_equal.Scalar", static_cast<sig::not_equal__Scalar*>(&ne_scalar_kernel));
    m.impl("bitwise_and.Tensor", static_cast<sig::bitwise_and__Tensor*>(&bitwise_and_tensor_kernel));
    m.impl("bitwise_and.Scalar", static_cast<sig::bitwise_and__Scalar*>(&bitwise_and_scalar_kernel));
    m.impl("bitwise_and.Scalar_Tensor",
           static_cast<sig::bitwise_and__Scalar_Tensor*>(&bitwise_and_scalar_tensor_kernel));
    m.impl("bitwise_and_.Tensor",
           static_cast<sig::bitwise_and___Tensor*>(&bitwise_and__tensor_kernel));
    m.impl("bitwise_and_.Scalar",
           static_cast<sig::bitwise_and___Scalar*>(&bitwise_and__scalar_kernel));
    m.impl("bitwise_or.Tensor", static_cast<sig::bitwise_or__Tensor*>(&bitwise_or_tensor_kernel));
    m.impl("bitwise_or.Scalar", static_cast<sig::bitwise_or__Scalar*>(&bitwise_or_scalar_kernel));
    m.impl("bitwise_or.Scalar_Tensor",
           static_cast<sig::bitwise_or__Scalar_Tensor*>(&bitwise_or_scalar_tensor_kernel));
    m.impl("bitwise_or_.Tensor",
           static_cast<sig::bitwise_or___Tensor*>(&bitwise_or__tensor_kernel));
    m.impl("bitwise_or_.Scalar",
           static_cast<sig::bitwise_or___Scalar*>(&bitwise_or__scalar_kernel));
    m.impl("bitwise_xor.Tensor", static_cast<sig::bitwise_xor__Tensor*>(&bitwise_xor_tensor_kernel));
    m.impl("bitwise_xor.Scalar", static_cast<sig::bitwise_xor__Scalar*>(&bitwise_xor_scalar_kernel));
    m.impl("bitwise_xor.Scalar_Tensor",
           static_cast<sig::bitwise_xor__Scalar_Tensor*>(&bitwise_xor_scalar_tensor_kernel));
    m.impl("bitwise_xor_.Tensor",
           static_cast<sig::bitwise_xor___Tensor*>(&bitwise_xor__tensor_kernel));
    m.impl("bitwise_xor_.Scalar",
           static_cast<sig::bitwise_xor___Scalar*>(&bitwise_xor__scalar_kernel));
    m.impl("bitwise_left_shift.Tensor",
           static_cast<sig::bitwise_left_shift__Tensor*>(&bitwise_left_shift_tensor_kernel));
    m.impl("bitwise_left_shift.Tensor_Scalar",
           static_cast<sig::bitwise_left_shift__Tensor_Scalar*>(
               &bitwise_left_shift_scalar_kernel));
    m.impl("bitwise_left_shift.Scalar_Tensor",
           static_cast<sig::bitwise_left_shift__Scalar_Tensor*>(
               &bitwise_left_shift_scalar_tensor_kernel));
    m.impl("bitwise_left_shift_.Tensor",
           static_cast<sig::bitwise_left_shift___Tensor*>(&bitwise_left_shift__tensor_kernel));
    m.impl("bitwise_left_shift_.Tensor_Scalar",
           static_cast<sig::bitwise_left_shift___Tensor_Scalar*>(
               &bitwise_left_shift__scalar_kernel));
    m.impl("bitwise_right_shift.Tensor",
           static_cast<sig::bitwise_right_shift__Tensor*>(&bitwise_right_shift_tensor_kernel));
    m.impl("bitwise_right_shift.Tensor_Scalar",
           static_cast<sig::bitwise_right_shift__Tensor_Scalar*>(
               &bitwise_right_shift_scalar_kernel));
    m.impl("bitwise_right_shift.Scalar_Tensor",
           static_cast<sig::bitwise_right_shift__Scalar_Tensor*>(
               &bitwise_right_shift_scalar_tensor_kernel));
    m.impl("bitwise_right_shift_.Tensor",
           static_cast<sig::bitwise_right_shift___Tensor*>(&bitwise_right_shift__tensor_kernel));
    m.impl("bitwise_right_shift_.Tensor_Scalar",
           static_cast<sig::bitwise_right_shift___Tensor_Scalar*>(
               &bitwise_right_shift__scalar_kernel));
    m.impl("__iand__.Tensor",
           static_cast<sig::__iand____Tensor*>(&bitwise_and__tensor_kernel));
    m.impl("__iand__.Scalar",
           static_cast<sig::__iand____Scalar*>(&bitwise_and__scalar_kernel));
    m.impl("__ior__.Tensor", static_cast<sig::__ior____Tensor*>(&bitwise_or__tensor_kernel));
    m.impl("__ior__.Scalar", static_cast<sig::__ior____Scalar*>(&bitwise_or__scalar_kernel));
    m.impl("__ixor__.Tensor", static_cast<sig::__ixor____Tensor*>(&bitwise_xor__tensor_kernel));
    m.impl("__ixor__.Scalar", static_cast<sig::__ixor____Scalar*>(&bitwise_xor__scalar_kernel));
    m.impl("__lshift__.Tensor",
           static_cast<sig::__lshift____Tensor*>(&bitwise_left_shift_tensor_kernel));
    m.impl("__lshift__.Scalar",
           static_cast<sig::__lshift____Scalar*>(&bitwise_left_shift_scalar_kernel));
    m.impl("__rshift__.Tensor",
           static_cast<sig::__rshift____Tensor*>(&bitwise_right_shift_tensor_kernel));
    m.impl("__rshift__.Scalar",
           static_cast<sig::__rshift____Scalar*>(&bitwise_right_shift_scalar_kernel));
    m.impl("__ilshift__.Tensor",
           static_cast<sig::__ilshift____Tensor*>(&bitwise_left_shift__tensor_kernel));
    m.impl("__ilshift__.Scalar",
           static_cast<sig::__ilshift____Scalar*>(&bitwise_left_shift__scalar_kernel));
    m.impl("__irshift__.Tensor",
           static_cast<sig::__irshift____Tensor*>(&bitwise_right_shift__tensor_kernel));
    m.impl("__irshift__.Scalar",
           static_cast<sig::__irshift____Scalar*>(&bitwise_right_shift__scalar_kernel));
    m.impl("mul_.Scalar", static_cast<sig::mul___Scalar*>(&mul__scalar_kernel));
    m.impl("div_.Scalar", static_cast<sig::div___Scalar*>(&div__scalar_kernel));
    m.impl("pow.Tensor_Scalar", static_cast<sig::pow__Tensor_Scalar*>(&pow_scalar_kernel));
    m.impl("eq.Tensor", static_cast<sig::eq__Tensor*>(&eq_tensor_kernel));
    m.impl("ne.Tensor", static_cast<sig::ne__Tensor*>(&ne_tensor_kernel));
    m.impl("lt.Tensor", static_cast<sig::lt__Tensor*>(&lt_tensor_kernel));
    m.impl("gt.Tensor", static_cast<sig::gt__Tensor*>(&gt_tensor_kernel));
    m.impl("ge.Tensor", static_cast<sig::ge__Tensor*>(&ge_tensor_kernel));
    m.impl("le.Tensor", static_cast<sig::le__Tensor*>(&le_tensor_kernel));
    m.impl("eq.Scalar", static_cast<sig::eq__Scalar*>(&eq_scalar_kernel));
    m.impl("ne.Scalar", static_cast<sig::ne__Scalar*>(&ne_scalar_kernel));
    m.impl("lt.Scalar", static_cast<sig::lt__Scalar*>(&lt_scalar_kernel));
    m.impl("gt.Scalar", static_cast<sig::gt__Scalar*>(&gt_scalar_kernel));
    m.impl("ge.Scalar", static_cast<sig::ge__Scalar*>(&ge_scalar_kernel));
    m.impl("le.Scalar", static_cast<sig::le__Scalar*>(&le_scalar_kernel));
    m.impl("maximum", static_cast<sig::maximum*>(&maximum_kernel));
    m.impl("fmax", static_cast<sig::fmax*>(&fmax_kernel));
    m.impl("fmin", static_cast<sig::fmin*>(&fmin_kernel));
    m.impl("minimum", static_cast<sig::minimum*>(&minimum_kernel));
    m.impl("clamp", static_cast<sig::clamp*>(&clamp_kernel));
    m.impl("clamp_backward", static_cast<sig::clamp_backward*>(&clamp_backward_kernel));
    m.impl("clamp_min", static_cast<sig::clamp_min*>(&clamp_min_kernel));
    m.impl("clamp_max", static_cast<sig::clamp_max*>(&clamp_max_kernel));
    m.impl("clamp_min.Tensor", static_cast<sig::clamp_min__Tensor*>(&clamp_min_tensor_kernel));
    m.impl("clamp_max.Tensor", static_cast<sig::clamp_max__Tensor*>(&clamp_max_tensor_kernel));
    m.impl("clamp.Tensor", static_cast<sig::clamp__Tensor*>(&clamp_tensor_kernel));
    m.impl("clamp_", static_cast<sig::clamp_*>(&clamp__kernel));
    m.impl("clamp_min_", static_cast<sig::clamp_min_*>(&clamp_min__kernel));
    m.impl("clamp_max_", static_cast<sig::clamp_max_*>(&clamp_max__kernel));
    m.impl("clamp_.Tensor", static_cast<sig::clamp___Tensor*>(&clamp___tensor_kernel));
    m.impl("clamp_min_.Tensor", static_cast<sig::clamp_min___Tensor*>(&clamp_min___tensor_kernel));
    m.impl("clamp_max_.Tensor", static_cast<sig::clamp_max___Tensor*>(&clamp_max___tensor_kernel));
    // The older spelling of the bound family keeps the same writing form.
    m.impl("clip_", static_cast<sig::clip_*>(&clamp__kernel));
    m.impl("logaddexp", static_cast<sig::logaddexp*>(&logaddexp_kernel));
    m.impl("logaddexp2", static_cast<sig::logaddexp2*>(&logaddexp2_kernel));
    m.impl("addr", static_cast<sig::addr*>(&addr_kernel));
    m.impl("addr_", static_cast<sig::addr_*>(&addr__kernel));
    m.impl("floor_divide", static_cast<sig::floor_divide*>(&floor_divide_kernel));
    m.impl("floor_divide_.Tensor", static_cast<sig::floor_divide___Tensor*>(&floor_divide__kernel));
    m.impl("floor_divide.Scalar",
           static_cast<sig::floor_divide__Scalar*>(&floor_divide_scalar_kernel));
    m.impl("floor_divide_.Scalar",
           static_cast<sig::floor_divide___Scalar*>(&floor_divide__scalar_kernel));
    m.impl("atan2", static_cast<sig::atan2*>(&atan2_kernel));
    m.impl("atan2_", static_cast<sig::atan2_*>(&atan2__kernel));
    m.impl("arctan2_", static_cast<sig::arctan2_*>(&arctan2__kernel));
    m.impl("xlog1py", static_cast<sig::xlog1py*>(&xlog1py_kernel));
    m.impl("copysign.Tensor", static_cast<sig::copysign__Tensor*>(&copysign_tensor_kernel));
    m.impl("copysign.Scalar", static_cast<sig::copysign__Scalar*>(&copysign_scalar_kernel));
    m.impl("squared_difference", static_cast<sig::squared_difference*>(&squared_difference_kernel));
    m.impl("xlogy", static_cast<sig::xlogy*>(&xlogy_tensor_kernel));
    m.impl("xlogy.Tensor", static_cast<sig::xlogy__Tensor*>(&xlogy_tensor_kernel));
    m.impl("xlogy.Scalar_Self",
           static_cast<sig::xlogy__Scalar_Self*>(&xlogy_scalar_self_kernel));
    m.impl("xlogy.Scalar_Other",
           static_cast<sig::xlogy__Scalar_Other*>(&xlogy_scalar_other_kernel));
    m.impl("xlogy_", static_cast<sig::xlogy_*>(&xlogy__tensor_kernel));
    m.impl("xlogy_.Tensor", static_cast<sig::xlogy___Tensor*>(&xlogy__tensor_kernel));
    m.impl("xlogy_.Scalar_Other",
           static_cast<sig::xlogy___Scalar_Other*>(&xlogy__scalar_other_kernel));
    m.impl("hypot", static_cast<sig::hypot*>(&hypot_kernel));
    m.impl("hypot_", static_cast<sig::hypot_*>(&hypot__kernel));
    m.impl("lerp", static_cast<sig::lerp*>(&lerp_scalar_kernel));
    m.impl("lerp.Tensor", static_cast<sig::lerp__Tensor*>(&lerp_tensor_kernel));
    m.impl("lerp_.Scalar", static_cast<sig::lerp___Scalar*>(&lerp__scalar_kernel));
    m.impl("lerp_.Tensor", static_cast<sig::lerp___Tensor*>(&lerp__tensor_kernel));
    m.impl("addcmul", static_cast<sig::addcmul*>(&addcmul_kernel));
    m.impl("addcmul_", static_cast<sig::addcmul_*>(&addcmul__kernel));
    m.impl("addcdiv", static_cast<sig::addcdiv*>(&addcdiv_kernel));
    m.impl("addcdiv_", static_cast<sig::addcdiv_*>(&addcdiv__kernel));
}

} // namespace npu
} // namespace tensorplay
