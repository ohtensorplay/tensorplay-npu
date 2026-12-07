// Elementwise arithmetic through the Ascend operator library: add, sub, mul
// and div with broadcasting, their in-place forms, the scalar forms and a
// tensor raised to a scalar power.  Operands the device cannot compute in
// (integers, float64, a host operand that is not a 0-d scalar) run through
// the host fallback.

#include <optional>

#include "AscendOpApi.h"
#include "AscendTensor.h"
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
std::optional<Tensor> binary(const Tensor& a, const Tensor& b, double alpha, BinOp op,
                             const std::optional<Tensor>& out) {
    const bool a_device = a.device().is_privateuse1();
    const bool b_device = b.device().is_privateuse1();
    if (!(a_device || is_host_scalar(a)) || !(b_device || is_host_scalar(b))) return std::nullopt;
    if (!a_device && !b_device) return std::nullopt;
    if ((a_device && has_negative_stride(a)) || (b_device && has_negative_stride(b))) {
        return std::nullopt;
    }
    if (op == BinOp::Div && alpha != 1.0) return std::nullopt;
    const DType dtype = binary_result_dtype(a, b);
    if (!is_native_float(dtype)) return std::nullopt;
    const std::vector<int64_t> shape = broadcast_shapes(a.sizes(), b.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) return std::nullopt;
    const bool inplace = out.has_value();
    if (inplace) {
        if (!out->device().is_privateuse1() || out->dtype() != dtype ||
            out->sizes().vec() != shape || a.dtype() != dtype) {
            return std::nullopt;
        }
    }
    const bool both = a_device && b_device;
    const bool scalar_first = !a_device;
    if (scalar_first && op == BinOp::Div) return std::nullopt;

    // Every entry point the call would need, before any allocation.
    const OpApi* primary = nullptr;
    const OpApi* secondary = nullptr;
    if (both) {
        primary = &(inplace ? pair_inplace_api(op) : pair_api(op));
    } else if (!scalar_first) {
        primary = &(inplace ? scalar_inplace_api(op) : scalar_api(op));
    } else if (op == BinOp::Mul || (op == BinOp::Add && alpha == 1.0)) {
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
        const double value = b.item().toDouble();
        const Tensor x = compute_operand(a, dtype);
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef tr = direct ? xr : args.tensor(target);
        const double scalar_value = op == BinOp::Mul ? alpha * value : value;
        emit_scalar(op, direct, index, xr, args.scalar(scalar_value, dtype),
                    args.scalar(alpha, dtype), tr);
        if (direct) return result;
    } else {
        const double value = a.item().toDouble();
        const Tensor x = compute_operand(b, dtype);
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef tr = direct ? xr : args.tensor(target);
        if (op == BinOp::Mul) {
            emit_scalar(BinOp::Mul, direct, index, xr, args.scalar(alpha * value, dtype),
                        args.scalar(alpha, dtype), tr);
        } else if (op == BinOp::Add && alpha == 1.0) {
            emit_scalar(BinOp::Add, direct, index, xr, args.scalar(value, dtype),
                        args.scalar(1.0, dtype), tr);
        } else {
            // value + alpha * x, or value - alpha * x: scale first, add after.
            const double scale = op == BinOp::Add ? alpha : -alpha;
            emit_scalar(BinOp::Mul, direct, index, xr, args.scalar(scale, dtype),
                        args.scalar(scale, dtype), tr);
            const AclTensorRef scaled = tr;
            emit_scalar(BinOp::Add, true, index, scaled, args.scalar(value, dtype),
                        args.scalar(1.0, dtype), AclTensorRef());
        }
        if (direct) return result;
    }
    if (strided_target) strided_copy(result, target);
    return result;
}

// self (op) alpha * value, one scalar entry point per op.
std::optional<Tensor> scalar_op(const Tensor& self, double value, double alpha, BinOp op,
                                const std::optional<Tensor>& out) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype())) return std::nullopt;
    if (self.dim() > kMaxAclDims || has_negative_stride(self)) return std::nullopt;
    const DType dtype = self.dtype();
    const bool inplace = out.has_value();
    if (inplace && (!out->device().is_privateuse1() || out->dtype() != dtype ||
                    out->sizes().vec() != self.sizes().vec())) {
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
    const double scalar_value = op == BinOp::Mul ? alpha * value : value;
    emit_scalar(op, direct, index, xr, args.scalar(scalar_value, dtype),
                args.scalar(alpha, dtype), tr);
    if (direct) return result;
    if (strided_target) strided_copy(result, target);
    return result;
}

// value - alpha * self: the device scales, the host constant adds.
std::optional<Tensor> rsub_scalar(const Tensor& self, double value, double alpha) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype())) return std::nullopt;
    if (self.dim() > kMaxAclDims || has_negative_stride(self)) return std::nullopt;
    const OpApi& scale = scalar_api(BinOp::Mul);
    const OpApi& shift = scalar_inplace_api(BinOp::Add);
    if (!scale.valid() || !shift.valid()) return std::nullopt;

    const DType dtype = self.dtype();
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const Tensor x = compute_operand(self, dtype);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    scale.run(index, xr, args.scalar(-alpha, dtype), outr);
    shift.run(index, outr, args.scalar(value, dtype), args.scalar(1.0, dtype));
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
                custom_add.run(index, xr, yr, outr);
            }
            return out;
        }
    }
    if (auto r = binary(self, other, alpha.toDouble(), BinOp::Add, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"add.Tensor", sig::add__Tensor>::call(self, other, alpha);
}

Tensor sub_kernel(const Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (auto r = binary(self, other, alpha.toDouble(), BinOp::Sub, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"sub.Tensor", sig::sub__Tensor>::call(self, other, alpha);
}

Tensor mul_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary(self, other, 1.0, BinOp::Mul, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"mul.Tensor", sig::mul__Tensor>::call(self, other);
}

Tensor div_kernel(const Tensor& self, const Tensor& other) {
    if (auto r = binary(self, other, 1.0, BinOp::Div, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"div.Tensor", sig::div__Tensor>::call(self, other);
}

Tensor& add__kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (binary(self, other, alpha.toDouble(), BinOp::Add, self)) return self;
    return cpu_fallback::Kernel<"add_.Tensor", sig::add___Tensor>::call(self, other, alpha);
}

Tensor& sub__kernel(Tensor& self, const Tensor& other, const Scalar& alpha) {
    if (binary(self, other, alpha.toDouble(), BinOp::Sub, self)) return self;
    return cpu_fallback::Kernel<"sub_.Tensor", sig::sub___Tensor>::call(self, other, alpha);
}

Tensor& mul__kernel(Tensor& self, const Tensor& other) {
    if (binary(self, other, 1.0, BinOp::Mul, self)) return self;
    return cpu_fallback::Kernel<"mul_.Tensor", sig::mul___Tensor>::call(self, other);
}

Tensor& div__kernel(Tensor& self, const Tensor& other) {
    if (binary(self, other, 1.0, BinOp::Div, self)) return self;
    return cpu_fallback::Kernel<"div_.Tensor", sig::div___Tensor>::call(self, other);
}

Tensor add_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = scalar_op(self, other.toDouble(), alpha.toDouble(), BinOp::Add, std::nullopt)) {
        return *r;
    }
    return cpu_fallback::Kernel<"add.Scalar", sig::add__Scalar>::call(self, other, alpha);
}

Tensor sub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = scalar_op(self, other.toDouble(), alpha.toDouble(), BinOp::Sub, std::nullopt)) {
        return *r;
    }
    return cpu_fallback::Kernel<"sub.Scalar", sig::sub__Scalar>::call(self, other, alpha);
}

Tensor rsub_scalar_kernel(const Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (auto r = rsub_scalar(self, other.toDouble(), alpha.toDouble())) return *r;
    return cpu_fallback::Kernel<"rsub.Scalar", sig::rsub__Scalar>::call(self, other, alpha);
}

Tensor mul_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = scalar_op(self, other.toDouble(), 1.0, BinOp::Mul, std::nullopt)) return *r;
    return cpu_fallback::Kernel<"mul.Scalar", sig::mul__Scalar>::call(self, other);
}

Tensor div_scalar_kernel(const Tensor& self, const Scalar& other) {
    if (auto r = scalar_op(self, other.toDouble(), 1.0, BinOp::Div, std::nullopt)) return *r;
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

Tensor& add__scalar_kernel(Tensor& self, const Scalar& other, const Scalar& alpha) {
    if (scalar_op(self, other.toDouble(), alpha.toDouble(), BinOp::Add, self)) return self;
    return cpu_fallback::Kernel<"add_.Scalar", sig::add___Scalar>::call(self, other, alpha);
}

Tensor& mul__scalar_kernel(Tensor& self, const Scalar& other) {
    if (scalar_op(self, other.toDouble(), 1.0, BinOp::Mul, self)) return self;
    return cpu_fallback::Kernel<"mul_.Scalar", sig::mul___Scalar>::call(self, other);
}

Tensor& div__scalar_kernel(Tensor& self, const Scalar& other) {
    if (scalar_op(self, other.toDouble(), 1.0, BinOp::Div, self)) return self;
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
    if (!native_compare(a, b) || !cmp_tensor_api(op).valid()) {
        switch (op) {
            case CmpOp::Eq: return cpu_fallback::Kernel<"eq.Tensor", sig::eq__Tensor>::call(a, b);
            case CmpOp::Ne: return cpu_fallback::Kernel<"ne.Tensor", sig::ne__Tensor>::call(a, b);
            case CmpOp::Lt: return cpu_fallback::Kernel<"lt.Tensor", sig::lt__Tensor>::call(a, b);
            case CmpOp::Gt: return cpu_fallback::Kernel<"gt.Tensor", sig::gt__Tensor>::call(a, b);
            case CmpOp::Ge: return cpu_fallback::Kernel<"ge.Tensor", sig::ge__Tensor>::call(a, b);
            default: return cpu_fallback::Kernel<"le.Tensor", sig::le__Tensor>::call(a, b);
        }
    }
    const DType dtype = a.dtype();
    const std::vector<int64_t> shape = broadcast_shapes(a.sizes(), b.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        switch (op) {
            case CmpOp::Eq: return cpu_fallback::Kernel<"eq.Tensor", sig::eq__Tensor>::call(a, b);
            case CmpOp::Ne: return cpu_fallback::Kernel<"ne.Tensor", sig::ne__Tensor>::call(a, b);
            case CmpOp::Lt: return cpu_fallback::Kernel<"lt.Tensor", sig::lt__Tensor>::call(a, b);
            case CmpOp::Gt: return cpu_fallback::Kernel<"gt.Tensor", sig::gt__Tensor>::call(a, b);
            case CmpOp::Ge: return cpu_fallback::Kernel<"ge.Tensor", sig::ge__Tensor>::call(a, b);
            default: return cpu_fallback::Kernel<"le.Tensor", sig::le__Tensor>::call(a, b);
        }
    }
    const int index = index_of(a.device());
    Tensor out = empty_on(shape, DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ar = args.tensor(a);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef outr = args.tensor(out);
    cmp_tensor_api(op).run(index, ar, br, outr);
    return out;
}

Tensor compare_scalar(const Tensor& self, const Scalar& other, CmpOp op) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        self.dim() > kMaxAclDims || has_negative_stride(self) || !cmp_scalar_api(op).valid()) {
        switch (op) {
            case CmpOp::Eq: return cpu_fallback::Kernel<"eq.Scalar", sig::eq__Scalar>::call(self, other);
            case CmpOp::Ne: return cpu_fallback::Kernel<"ne.Scalar", sig::ne__Scalar>::call(self, other);
            case CmpOp::Lt: return cpu_fallback::Kernel<"lt.Scalar", sig::lt__Scalar>::call(self, other);
            case CmpOp::Gt: return cpu_fallback::Kernel<"gt.Scalar", sig::gt__Scalar>::call(self, other);
            case CmpOp::Ge: return cpu_fallback::Kernel<"ge.Scalar", sig::ge__Scalar>::call(self, other);
            default: return cpu_fallback::Kernel<"le.Scalar", sig::le__Scalar>::call(self, other);
        }
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclScalarRef val = args.scalar(other, self.dtype());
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

Tensor maximum_kernel(const Tensor& self, const Tensor& other) {
    if (!native_compare(self, other) || !maximum_api().valid()) {
        return cpu_fallback::Kernel<"maximum", sig::maximum>::call(self, other);
    }
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"maximum", sig::maximum>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    maximum_api().run(index, sr, or_, outr);
    return out;
}

Tensor minimum_kernel(const Tensor& self, const Tensor& other) {
    if (!native_compare(self, other) || !minimum_api().valid()) {
        return cpu_fallback::Kernel<"minimum", sig::minimum>::call(self, other);
    }
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"minimum", sig::minimum>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    minimum_api().run(index, sr, or_, outr);
    return out;
}

// -- clamp ------------------------------------------------------------------

// A clamp reads up to two bounds; a scalar bound is handed to the operator as
// an optional scalar, a tensor bound as a broadcast operand.
bool clampable(const Tensor& t) {
    return t.device().is_privateuse1() && is_native_float(t.dtype()) && t.dim() <= kMaxAclDims &&
           !has_negative_stride(t);
}

const OpApi& clamp_tensor_api(bool lower) {
    static const OpApi min_api("aclnnClampMinTensor");
    static const OpApi max_api("aclnnClampMaxTensor");
    return lower ? min_api : max_api;
}

Tensor clamp_kernel(const Tensor& self, const std::optional<Scalar>& min,
                    const std::optional<Scalar>& max) {
    static const OpApi api("aclnnClamp");
    if (!clampable(self) || !api.valid() || (!min.has_value() && !max.has_value())) {
        return cpu_fallback::Kernel<"clamp", sig::clamp>::call(self, min, max);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclMaybeScalarRef lo = args.maybe_scalar(min, dtype);
    const AclMaybeScalarRef hi = args.maybe_scalar(max, dtype);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, lo, hi, outr);
    return out;
}

Tensor clamp_min_kernel(const Tensor& self, const Scalar& min) {
    static const OpApi api("aclnnClampMin");
    if (!clampable(self) || !api.valid()) {
        return cpu_fallback::Kernel<"clamp_min", sig::clamp_min>::call(self, min);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclScalarRef lo = args.scalar(min, dtype);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, lo, outr);
    return out;
}

Tensor clamp_max_kernel(const Tensor& self, const Scalar& max) {
    static const OpApi api("aclnnClampMax");
    if (!clampable(self) || !api.valid()) {
        return cpu_fallback::Kernel<"clamp_max", sig::clamp_max>::call(self, max);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclScalarRef hi = args.scalar(max, dtype);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, hi, outr);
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
    if (!is_native_float(dtype) || shape.empty() || shape.size() > kMaxAclDims) {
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
    static const OpApi api("aclnnClampTensor");
    const bool has_min = min.has_value() && min->defined();
    const bool has_max = max.has_value() && max->defined();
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
    if (!is_native_float(dtype) || shape.empty() || shape.size() > kMaxAclDims) {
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

// A writing clamp keeps its result in the operand when the operand is packed;
// otherwise the result is computed and copied back over it.
Tensor& clamp__kernel(Tensor& self, const std::optional<Scalar>& min,
                      const std::optional<Scalar>& max) {
    static const OpApi api("aclnnClamp");
    if (!clampable(self) || !api.valid() || (!min.has_value() && !max.has_value())) {
        return cpu_fallback::Kernel<"clamp_", sig::clamp_>::call(self, min, max);
    }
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

Tensor& clamp_min__kernel(Tensor& self, const Scalar& min) {
    static const OpApi api("aclnnClampMin");
    if (!clampable(self) || !api.valid()) {
        return cpu_fallback::Kernel<"clamp_min_", sig::clamp_min_>::call(self, min);
    }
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
    if (!clampable(self) || !api.valid()) {
        return cpu_fallback::Kernel<"clamp_max_", sig::clamp_max_>::call(self, max);
    }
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
    if (shape.empty() || shape.size() > kMaxAclDims) {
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
    if (shape.empty() || shape.size() > kMaxAclDims) {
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

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUBinaryKernels) {
    m.impl("add.Tensor", static_cast<sig::add__Tensor*>(&add_kernel));
    m.impl("sub.Tensor", static_cast<sig::sub__Tensor*>(&sub_kernel));
    m.impl("mul.Tensor", static_cast<sig::mul__Tensor*>(&mul_kernel));
    m.impl("div.Tensor", static_cast<sig::div__Tensor*>(&div_kernel));
    m.impl("add_.Tensor", static_cast<sig::add___Tensor*>(&add__kernel));
    m.impl("sub_.Tensor", static_cast<sig::sub___Tensor*>(&sub__kernel));
    m.impl("mul_.Tensor", static_cast<sig::mul___Tensor*>(&mul__kernel));
    m.impl("div_.Tensor", static_cast<sig::div___Tensor*>(&div__kernel));
    m.impl("add.Scalar", static_cast<sig::add__Scalar*>(&add_scalar_kernel));
    m.impl("sub.Scalar", static_cast<sig::sub__Scalar*>(&sub_scalar_kernel));
    m.impl("rsub.Scalar", static_cast<sig::rsub__Scalar*>(&rsub_scalar_kernel));
    m.impl("mul.Scalar", static_cast<sig::mul__Scalar*>(&mul_scalar_kernel));
    m.impl("div.Scalar", static_cast<sig::div__Scalar*>(&div_scalar_kernel));
    m.impl("add_.Scalar", static_cast<sig::add___Scalar*>(&add__scalar_kernel));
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
    m.impl("minimum", static_cast<sig::minimum*>(&minimum_kernel));
    m.impl("clamp", static_cast<sig::clamp*>(&clamp_kernel));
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
    m.impl("logaddexp", static_cast<sig::logaddexp*>(&logaddexp_kernel));
    m.impl("logaddexp2", static_cast<sig::logaddexp2*>(&logaddexp2_kernel));
    m.impl("addr", static_cast<sig::addr*>(&addr_kernel));
    m.impl("addr_", static_cast<sig::addr_*>(&addr__kernel));
}

} // namespace npu
} // namespace tensorplay
