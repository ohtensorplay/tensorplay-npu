// Selection, masking, boolean arithmetic and boolean reductions through the
// Ascend operator library: where, masked_fill, the logical and bitwise-not
// operators, isfinite/isclose and all/any.

#include <optional>
#include <vector>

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

bool device_operand(const Tensor& t) {
    return t.device().is_privateuse1() && t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

bool boolean_operand(const Tensor& t) {
    return device_operand(t) && (t.dtype() == DType::Bool || is_native_float(t.dtype()));
}

const OpApi& where_api() {
    static const OpApi api("aclnnSWhere");
    return api;
}

const OpApi& masked_fill_api() {
    static const OpApi api("aclnnInplaceMaskedFillScalar");
    return api;
}

const OpApi& logical_or_api() {
    static const OpApi api("aclnnLogicalOr");
    return api;
}

const OpApi& logical_or_inplace_api() {
    static const OpApi api("aclnnInplaceLogicalOr");
    return api;
}

const OpApi& all_api() {
    static const OpApi api("aclnnAll");
    return api;
}

const OpApi& any_api() {
    static const OpApi api("aclnnAny");
    return api;
}

// -- where ------------------------------------------------------------------

bool is_native_select_dtype(DType dtype) {
    return is_native_float(dtype) || dtype == DType::Int64 || dtype == DType::Int32 ||
           dtype == DType::Int16 || dtype == DType::Int8 || dtype == DType::UInt8 ||
           dtype == DType::Bool;
}

Tensor where_self_kernel(const Tensor& condition, const Tensor& self, const Tensor& other) {
    const bool native = device_operand(condition) && condition.dtype() == DType::Bool &&
                        device_operand(self) && device_operand(other) &&
                        is_native_select_dtype(self.dtype()) && self.dtype() == other.dtype() &&
                        where_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"where.self", sig::where__self>::call(condition, self, other);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> out_shape =
        broadcast_shapes(broadcast_shapes(self.sizes().vec(), other.sizes().vec()),
                         condition.sizes().vec());
    Tensor out = empty_on(out_shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef condr = args.tensor(condition);
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef otherr = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    where_api().run(index, condr, selfr, otherr, outr);
    return out;
}

// A constant the operator takes as a tensor: a zero-dimensional value of the
// element type of its companion operand.
Tensor scalar_on_device(const Scalar& value, DType dtype, int index) {
    Tensor t = empty_on({}, dtype, index);
    t.fill_(value);
    return t;
}

Tensor where_scalar_self_kernel(const Tensor& condition, const Scalar& self,
                                const Tensor& other) {
    if (!device_operand(condition) || condition.dtype() != DType::Bool ||
        !device_operand(other) || !is_native_select_dtype(other.dtype())) {
        return cpu_fallback::Kernel<"where.ScalarSelf", sig::where__ScalarSelf>::call(
            condition, self, other);
    }
    const int index = index_of(other.device());
    return where_self_kernel(condition, scalar_on_device(self, other.dtype(), index), other);
}

Tensor where_scalar_other_kernel(const Tensor& condition, const Tensor& self,
                                 const Scalar& other) {
    if (!device_operand(condition) || condition.dtype() != DType::Bool ||
        !device_operand(self) || !is_native_select_dtype(self.dtype())) {
        return cpu_fallback::Kernel<"where.ScalarOther", sig::where__ScalarOther>::call(
            condition, self, other);
    }
    const int index = index_of(self.device());
    return where_self_kernel(condition, self, scalar_on_device(other, self.dtype(), index));
}

// The two constants share one element type: a floating-point side selects the
// default single-precision type, and a pair of integer constants counts in
// int64.  A bare constant carries no width of its own, so widening it to
// double would only force the computation off the device.
DType where_scalar_common_dtype(const Scalar& self, const Scalar& other) {
    if (self.isFloatingPoint() || other.isFloatingPoint()) {
        return DType::Float32;
    }
    return DType::Int64;
}

Tensor where_scalar_scalar_kernel(const Tensor& condition, const Scalar& self,
                                  const Scalar& other) {
    if (self.isComplex() || other.isComplex()) {
        return cpu_fallback::Kernel<"where.Scalar", sig::where__Scalar>::call(
            condition, self, other);
    }
    const DType common = where_scalar_common_dtype(self, other);
    if (!device_operand(condition) || condition.dtype() != DType::Bool ||
        !is_native_select_dtype(common)) {
        return cpu_fallback::Kernel<"where.Scalar", sig::where__Scalar>::call(
            condition, self, other);
    }
    const int index = index_of(condition.device());
    return where_self_kernel(condition, scalar_on_device(self, common, index),
                             scalar_on_device(other, common, index));
}

// -- masked_fill ------------------------------------------------------------

// Mask may be broadcastable to self (e.g. [B, 1, S, S] onto [B, H, S, S]) and
// self may be any ACL-supported float, integer, or bool dtype.
bool masked_fill_native(const Tensor& self, const Tensor& mask) {
    if (!device_operand(self) || !device_operand(mask)) return false;
    aclDataType dt = ACL_DT_UNDEFINED;
    if (!acl_dtype_of(self.dtype(), &dt)) return false;
    if (mask.dtype() != DType::Bool && mask.dtype() != DType::UInt8) return false;
    const auto self_sizes = self.sizes();
    const auto mask_sizes = mask.sizes();
    if (mask_sizes.size() > self_sizes.size()) return false;
    const size_t offset = self_sizes.size() - mask_sizes.size();
    for (size_t i = 0; i < mask_sizes.size(); ++i) {
        if (mask_sizes[i] != self_sizes[offset + i] && mask_sizes[i] != 1) return false;
    }
    return true;
}

Tensor masked_fill_bool_mask(const Tensor& mask) {
    return mask.dtype() == DType::Bool ? mask : cast_on_device(mask, DType::Bool);
}

std::optional<Tensor> masked_fill_scalar_out(const Tensor& self, const Tensor& mask,
                                             const Scalar& value) {
    static const OpApi api("aclnnInplaceMaskedFillScalar");
    if (!masked_fill_native(self, mask) || !api.valid()) return std::nullopt;
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    strided_copy(out, self);
    const Tensor bmask = masked_fill_bool_mask(mask);
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    const AclTensorRef maskr = args.tensor(bmask);
    const AclScalarRef valr = args.scalar(value, self.dtype());
    api.run(index, outr, maskr, valr);
    return out;
}

bool masked_fill_scalar_inplace(Tensor& self, const Tensor& mask, const Scalar& value) {
    static const OpApi api("aclnnInplaceMaskedFillScalar");
    if (!masked_fill_native(self, mask) || !api.valid()) return false;
    const int index = index_of(self.device());
    if (self.numel() == 0) return true;
    const Tensor bmask = masked_fill_bool_mask(mask);
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef maskr = args.tensor(bmask);
        const AclScalarRef valr = args.scalar(value, self.dtype());
        api.run(index, selfr, maskr, valr);
        return true;
    }
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    strided_copy(out, self);
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    const AclTensorRef maskr = args.tensor(bmask);
    const AclScalarRef valr = args.scalar(value, self.dtype());
    api.run(index, outr, maskr, valr);
    strided_copy(self, out);
    return true;
}

std::optional<Tensor> masked_fill_tensor_out(const Tensor& self, const Tensor& mask,
                                             const Tensor& value) {
    if (value.device().is_cpu() && value.numel() == 1) {
        return masked_fill_scalar_out(self, mask, value.item());
    }
    static const OpApi api("aclnnInplaceMaskedFillTensor");
    if (!masked_fill_native(self, mask) || !value.device().is_privateuse1() ||
        value.dim() != 0 || !api.valid()) {
        return std::nullopt;
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    strided_copy(out, self);
    const Tensor bmask = masked_fill_bool_mask(mask);
    const Tensor fill = cast_on_device(value, self.dtype());
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    const AclTensorRef maskr = args.tensor(bmask);
    const AclTensorRef valr = args.tensor_0d(fill);
    api.run(index, outr, maskr, valr);
    return out;
}

bool masked_fill_tensor_inplace(Tensor& self, const Tensor& mask, const Tensor& value) {
    if (value.device().is_cpu() && value.numel() == 1) {
        return masked_fill_scalar_inplace(self, mask, value.item());
    }
    static const OpApi api("aclnnInplaceMaskedFillTensor");
    if (!masked_fill_native(self, mask) || !value.device().is_privateuse1() ||
        value.dim() != 0 || !api.valid()) {
        return false;
    }
    const int index = index_of(self.device());
    if (self.numel() == 0) return true;
    const Tensor bmask = masked_fill_bool_mask(mask);
    const Tensor fill = cast_on_device(value, self.dtype());
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef maskr = args.tensor(bmask);
        const AclTensorRef valr = args.tensor_0d(fill);
        api.run(index, selfr, maskr, valr);
        return true;
    }
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    strided_copy(out, self);
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    const AclTensorRef maskr = args.tensor(bmask);
    const AclTensorRef valr = args.tensor_0d(fill);
    api.run(index, outr, maskr, valr);
    strided_copy(self, out);
    return true;
}

Tensor masked_fill_scalar_kernel(const Tensor& self, const Tensor& mask, const Scalar& value) {
    if (auto r = masked_fill_scalar_out(self, mask, value)) return *r;
    return cpu_fallback::Kernel<"masked_fill", sig::masked_fill>::call(self, mask, value);
}

Tensor& masked_fill_scalar__kernel(Tensor& self, const Tensor& mask, const Scalar& value) {
    if (masked_fill_scalar_inplace(self, mask, value)) return self;
    return cpu_fallback::Kernel<"masked_fill_", sig::masked_fill_>::call(self, mask, value);
}

Tensor masked_fill_scalar_alt_kernel(const Tensor& self, const Tensor& mask,
                                     const Scalar& value) {
    if (auto r = masked_fill_scalar_out(self, mask, value)) return *r;
    return cpu_fallback::Kernel<"masked_fill.Scalar", sig::masked_fill__Scalar>::call(
        self, mask, value);
}

Tensor& masked_fill_scalar_alt__kernel(Tensor& self, const Tensor& mask, const Scalar& value) {
    if (masked_fill_scalar_inplace(self, mask, value)) return self;
    return cpu_fallback::Kernel<"masked_fill_.Scalar", sig::masked_fill___Scalar>::call(
        self, mask, value);
}

Tensor masked_fill_tensor_kernel(const Tensor& self, const Tensor& mask, const Tensor& value) {
    if (auto r = masked_fill_tensor_out(self, mask, value)) return *r;
    return cpu_fallback::Kernel<"masked_fill.Tensor", sig::masked_fill__Tensor>::call(
        self, mask, value);
}

Tensor& masked_fill_tensor__kernel(Tensor& self, const Tensor& mask, const Tensor& value) {
    if (masked_fill_tensor_inplace(self, mask, value)) return self;
    return cpu_fallback::Kernel<"masked_fill_.Tensor", sig::masked_fill___Tensor>::call(
        self, mask, value);
}

// -- logical_or -------------------------------------------------------------

Tensor logical_or_kernel(const Tensor& self, const Tensor& other) {
    const bool native = boolean_operand(self) && boolean_operand(other) &&
                        logical_or_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"logical_or", sig::logical_or>::call(self, other);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> out_shape =
        broadcast_shapes(self.sizes().vec(), other.sizes().vec());
    Tensor out = empty_on(out_shape, DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef otherr = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    logical_or_api().run(index, selfr, otherr, outr);
    return out;
}

Tensor& logical_or__kernel(Tensor& self, const Tensor& other) {
    const bool native = device_operand(self) && self.dtype() == DType::Bool &&
                        self.is_contiguous() && boolean_operand(other) &&
                        broadcast_shapes(self.sizes().vec(), other.sizes().vec()) ==
                            self.sizes().vec() &&
                        logical_or_inplace_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"logical_or_", sig::logical_or_>::call(self, other);
    }
    const int index = index_of(self.device());
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef otherr = args.tensor(other);
    logical_or_inplace_api().run(index, selfr, otherr);
    return self;
}

// -- logical_and / logical_xor / logical_not / bitwise_not -------------------

// Operands of a logical operator are read for truthiness, so any element type
// the device can hold is usable; the device operator itself takes booleans,
// so a non-boolean operand is cast first.
Tensor as_boolean(const Tensor& t) {
    return t.dtype() == DType::Bool ? t : cast_on_device(t, DType::Bool);
}

Tensor logical_and_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnLogicalAnd");
    const bool native = boolean_operand(self) && boolean_operand(other) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"logical_and", sig::logical_and>::call(self, other);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> out_shape =
        broadcast_shapes(self.sizes().vec(), other.sizes().vec());
    if (out_shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"logical_and", sig::logical_and>::call(self, other);
    }
    Tensor out = empty_on(out_shape, DType::Bool, index);
    if (out.numel() == 0) return out;
    const Tensor a = as_boolean(self);
    const Tensor b = as_boolean(other);
    AclArgs args;
    const AclTensorRef ar = args.tensor(a);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, ar, br, outr);
    return out;
}

Tensor logical_xor_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnLogicalXor");
    const bool native = boolean_operand(self) && boolean_operand(other) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"logical_xor", sig::logical_xor>::call(self, other);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> out_shape =
        broadcast_shapes(self.sizes().vec(), other.sizes().vec());
    if (out_shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"logical_xor", sig::logical_xor>::call(self, other);
    }
    Tensor out = empty_on(out_shape, DType::Bool, index);
    if (out.numel() == 0) return out;
    const Tensor a = as_boolean(self);
    const Tensor b = as_boolean(other);
    AclArgs args;
    const AclTensorRef ar = args.tensor(a);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, ar, br, outr);
    return out;
}

Tensor logical_not_kernel(const Tensor& self) {
    static const OpApi api("aclnnLogicalNot");
    const bool native = boolean_operand(self) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"logical_not", sig::logical_not>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    const Tensor input = as_boolean(self);
    AclArgs args;
    const AclTensorRef xr = args.tensor(input);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return out;
}

// The boolean spelling negates logically; the integer spelling flips bits and
// runs on the host, which is where non-floating element types are handled.
// A flag operand is complemented as a truth value, an integer one bit by bit;
// the operator picks the reading from the operand's own type.
bool complementable(DType dtype) {
    return dtype == DType::Bool || dtype == DType::Int8 || dtype == DType::UInt8 ||
           dtype == DType::Int16 || dtype == DType::Int32 || dtype == DType::Int64;
}

Tensor bitwise_not_kernel(const Tensor& self) {
    static const OpApi api("aclnnBitwiseNot");
    const bool native = device_operand(self) && complementable(self.dtype()) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"bitwise_not", sig::bitwise_not>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return out;
}

// The writing form: a dense operand is complemented in its own storage, a
// strided one is complemented dense and written back.
Tensor& bitwise_not__kernel(Tensor& self) {
    static const OpApi api("aclnnBitwiseNot");
    if (self.numel() == 0) return self;
    if (self.is_contiguous() && device_operand(self) && complementable(self.dtype()) &&
        api.valid()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef result = args.tensor(self);
        api.run(index_of(self.device()), selfr, result);
        return self;
    }
    Tensor out = bitwise_not_kernel(self);
    strided_copy(self, out);
    return self;
}

Tensor& logical_and__kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnInplaceLogicalAnd");
    const bool native = device_operand(self) && self.dtype() == DType::Bool &&
                        self.is_contiguous() && boolean_operand(other) &&
                        broadcast_shapes(self.sizes().vec(), other.sizes().vec()) ==
                            self.sizes().vec() &&
                        api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"logical_and_", sig::logical_and_>::call(self, other);
    }
    if (self.numel() == 0) return self;
    const Tensor b = as_boolean(other);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef br = args.tensor(b);
    api.run(index_of(self.device()), selfr, br);
    return self;
}

Tensor& logical_not__kernel(Tensor& self) {
    static const OpApi api("aclnnInplaceLogicalNot");
    const bool native = device_operand(self) && self.dtype() == DType::Bool &&
                        self.is_contiguous() && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"logical_not_", sig::logical_not_>::call(self);
    }
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    api.run(index_of(self.device()), selfr);
    return self;
}

// A boolean operand written in place: the result fits the operand's own
// shape, so the exclusive comparison lands straight back over it.
Tensor& logical_xor__kernel(Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnLogicalXor");
    const bool native = device_operand(self) && self.dtype() == DType::Bool &&
                        self.is_contiguous() && boolean_operand(other) &&
                        broadcast_shapes(self.sizes().vec(), other.sizes().vec()) ==
                            self.sizes().vec() &&
                        api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"logical_xor_", sig::logical_xor_>::call(self, other);
    }
    if (self.numel() == 0) return self;
    const Tensor b = as_boolean(other);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef result = args.tensor(self);
    api.run(index_of(self.device()), selfr, br, result);
    return self;
}

// -- masked_scatter ----------------------------------------------------------

// The library writes in place only, so the out-of-place form starts from a copy
// of the operand and the writing form works on the operand itself.
bool masked_scatter_operands(const Tensor& self, const Tensor& mask, const Tensor& source) {
    return device_operand(self) && is_native_select_dtype(self.dtype()) && mask.dtype() == DType::Bool &&
           device_operand(mask) && device_operand(source) && source.dtype() == self.dtype() &&
           broadcast_shapes(self.sizes().vec(), mask.sizes().vec()) == self.sizes().vec();
}

Tensor masked_scatter_kernel(const Tensor& self, const Tensor& mask, const Tensor& source) {
    static const OpApi api("aclnnInplaceMaskedScatter");
    if (!masked_scatter_operands(self, mask, source) || !api.valid()) {
        return cpu_fallback::Kernel<"masked_scatter", sig::masked_scatter>::call(self, mask,
                                                                                 source);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    strided_copy(out, self);
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    const AclTensorRef maskr = args.tensor(mask);
    const AclTensorRef sourcer = args.tensor(source);
    api.run(index, outr, maskr, sourcer);
    return out;
}

Tensor& masked_scatter__kernel(Tensor& self, const Tensor& mask, const Tensor& source) {
    static const OpApi api("aclnnInplaceMaskedScatter");
    if (!masked_scatter_operands(self, mask, source) || !api.valid()) {
        return cpu_fallback::Kernel<"masked_scatter_", sig::masked_scatter_>::call(self, mask,
                                                                                    source);
    }
    if (self.numel() == 0) return self;
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef maskr = args.tensor(mask);
        const AclTensorRef sourcer = args.tensor(source);
        api.run(index_of(self.device()), selfr, maskr, sourcer);
        return self;
    }
    strided_copy(self, masked_scatter_kernel(self, mask, source));
    return self;
}

// -- isnan / isinf -----------------------------------------------------------

// A value that differs from itself is not a number.  The comparison reports
// equality element by element and the negation flips it, so the answer comes
// from two device operators and never leaves the device.
Tensor isnan_kernel(const Tensor& self) {
    if (!device_operand(self) || !is_native_float(self.dtype()) || self.dim() == 0) {
        return cpu_fallback::Kernel<"isnan", sig::isnan>::call(self);
    }
    return logical_not_kernel(self.eq(self));
}

Tensor isinf_kernel(const Tensor& self) {
    static const OpApi api("aclnnIsInf");
    const bool native = device_operand(self) && is_native_float(self.dtype()) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"isinf", sig::isinf>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return out;
}

// -- isfinite / isclose ------------------------------------------------------

Tensor isfinite_kernel(const Tensor& self) {
    static const OpApi api("aclnnIsFinite");
    const bool native = device_operand(self) && is_native_float(self.dtype()) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"isfinite", sig::isfinite>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return out;
}

Tensor isposinf_kernel(const Tensor& self) {
    static const OpApi api("aclnnIsPosInf");
    const bool native = device_operand(self) && is_native_float(self.dtype()) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"isposinf", sig::isposinf>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return out;
}

Tensor isneginf_kernel(const Tensor& self) {
    static const OpApi api("aclnnIsNegInf");
    const bool native = device_operand(self) && is_native_float(self.dtype()) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"isneginf", sig::isneginf>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return out;
}

Tensor isclose_kernel(const Tensor& self, const Tensor& other, double rtol, double atol,
                      bool equal_nan) {
    static const OpApi api("aclnnIsClose");
    const bool native = device_operand(self) && device_operand(other) &&
                        self.dtype() == other.dtype() && is_native_float(self.dtype()) &&
                        api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"isclose", sig::isclose>::call(self, other, rtol, atol,
                                                                   equal_nan);
    }
    const int index = index_of(self.device());
    const std::vector<int64_t> out_shape =
        broadcast_shapes(self.sizes().vec(), other.sizes().vec());
    if (out_shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"isclose", sig::isclose>::call(self, other, rtol, atol,
                                                                   equal_nan);
    }
    Tensor out = empty_on(out_shape, DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ar = args.tensor(self);
    const AclTensorRef br = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, ar, br, rtol, atol, equal_nan, outr);
    return out;
}

// -- all / any --------------------------------------------------------------

// Reduce every element (``dims`` empty) or the named axes to booleans.  The
// operator writes a keepdim-shaped result; the axes are viewed away here.
Tensor reduce_all_any(const Tensor& self, const std::vector<int64_t>& dims, bool keepdim,
                      const OpApi& api) {
    const int index = index_of(self.device());
    const int64_t nd = self.dim();
    std::vector<bool> reduced_axis(static_cast<size_t>(nd), false);
    if (dims.empty()) {
        for (int64_t i = 0; i < nd; ++i) reduced_axis[static_cast<size_t>(i)] = true;
    } else {
        for (int64_t d : dims) {
            if (d < 0) d += nd;
            TP_CHECK(d >= 0 && d < nd, "reduction: dimension ", d, " out of range for rank ", nd);
            reduced_axis[static_cast<size_t>(d)] = true;
        }
    }
    std::vector<int64_t> axes;
    std::vector<int64_t> keep_shape = self.sizes().vec();
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (reduced_axis[static_cast<size_t>(i)]) {
            axes.push_back(i);
            keep_shape[static_cast<size_t>(i)] = 1;
            if (keepdim) final_shape.push_back(1);
        } else {
            final_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
        }
    }
    Tensor out = empty_on(keep_shape, DType::Bool, index);
    if (out.numel() == 0) return keepdim ? out : out.view(final_shape);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclIntArrayRef dimsr = args.ints(axes);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, selfr, dimsr, true, outr);
    return keepdim ? out : out.view(final_shape);
}

bool native_boolean_reduce(const Tensor& self, const OpApi& api) {
    return boolean_operand(self) && self.numel() > 0 && api.valid();
}

Tensor all_kernel(const Tensor& self) {
    if (!native_boolean_reduce(self, all_api())) {
        return cpu_fallback::Kernel<"all", sig::all>::call(self);
    }
    return reduce_all_any(self, {}, false, all_api());
}

Tensor all_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    if (!native_boolean_reduce(self, all_api())) {
        return cpu_fallback::Kernel<"all.dim", sig::all__dim>::call(self, dim, keepdim);
    }
    return reduce_all_any(self, {dim}, keepdim, all_api());
}

Tensor all_dims_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& dim,
                       bool keepdim) {
    if (!native_boolean_reduce(self, all_api())) {
        return cpu_fallback::Kernel<"all.dims", sig::all__dims>::call(self, dim, keepdim);
    }
    return reduce_all_any(self, dim.value_or(std::vector<int64_t>{}), keepdim, all_api());
}

Tensor any_kernel(const Tensor& self) {
    if (!native_boolean_reduce(self, any_api())) {
        return cpu_fallback::Kernel<"any", sig::any>::call(self);
    }
    return reduce_all_any(self, {}, false, any_api());
}

Tensor any_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    if (!native_boolean_reduce(self, any_api())) {
        return cpu_fallback::Kernel<"any.dim", sig::any__dim>::call(self, dim, keepdim);
    }
    return reduce_all_any(self, {dim}, keepdim, any_api());
}

Tensor any_dims_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& dim,
                       bool keepdim) {
    if (!native_boolean_reduce(self, any_api())) {
        return cpu_fallback::Kernel<"any.dims", sig::any__dims>::call(self, dim, keepdim);
    }
    return reduce_all_any(self, dim.value_or(std::vector<int64_t>{}), keepdim, any_api());
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPULogicalKernels) {
    m.impl("where.self", static_cast<sig::where__self*>(&where_self_kernel));
    m.impl("where.ScalarSelf",
           static_cast<sig::where__ScalarSelf*>(&where_scalar_self_kernel));
    m.impl("where.ScalarOther",
           static_cast<sig::where__ScalarOther*>(&where_scalar_other_kernel));
    m.impl("where.Scalar",
           static_cast<sig::where__Scalar*>(&where_scalar_scalar_kernel));
    m.impl("masked_fill", static_cast<sig::masked_fill*>(&masked_fill_scalar_kernel));
    m.impl("masked_fill_", static_cast<sig::masked_fill_*>(&masked_fill_scalar__kernel));
    m.impl("masked_fill.Scalar",
           static_cast<sig::masked_fill__Scalar*>(&masked_fill_scalar_alt_kernel));
    m.impl("masked_fill_.Scalar",
           static_cast<sig::masked_fill___Scalar*>(&masked_fill_scalar_alt__kernel));
    m.impl("masked_fill.Tensor",
           static_cast<sig::masked_fill__Tensor*>(&masked_fill_tensor_kernel));
    m.impl("masked_fill_.Tensor",
           static_cast<sig::masked_fill___Tensor*>(&masked_fill_tensor__kernel));
    m.impl("logical_or", static_cast<sig::logical_or*>(&logical_or_kernel));
    m.impl("logical_or_", static_cast<sig::logical_or_*>(&logical_or__kernel));
    m.impl("logical_and", static_cast<sig::logical_and*>(&logical_and_kernel));
    m.impl("logical_xor", static_cast<sig::logical_xor*>(&logical_xor_kernel));
    m.impl("logical_xor_", static_cast<sig::logical_xor_*>(&logical_xor__kernel));
    m.impl("masked_scatter", static_cast<sig::masked_scatter*>(&masked_scatter_kernel));
    m.impl("masked_scatter_", static_cast<sig::masked_scatter_*>(&masked_scatter__kernel));
    m.impl("logical_not", static_cast<sig::logical_not*>(&logical_not_kernel));
    m.impl("bitwise_not", static_cast<sig::bitwise_not*>(&bitwise_not_kernel));
    m.impl("bitwise_not_", static_cast<sig::bitwise_not_*>(&bitwise_not__kernel));
    m.impl("logical_and_", static_cast<sig::logical_and_*>(&logical_and__kernel));
    m.impl("logical_not_", static_cast<sig::logical_not_*>(&logical_not__kernel));
    m.impl("isnan", static_cast<sig::isnan*>(&isnan_kernel));
    m.impl("isinf", static_cast<sig::isinf*>(&isinf_kernel));
    m.impl("isfinite", static_cast<sig::isfinite*>(&isfinite_kernel));
    m.impl("isposinf", static_cast<sig::isposinf*>(&isposinf_kernel));
    m.impl("isneginf", static_cast<sig::isneginf*>(&isneginf_kernel));
    m.impl("isclose", static_cast<sig::isclose*>(&isclose_kernel));
    m.impl("all", static_cast<sig::all*>(&all_kernel));
    m.impl("all.dim", static_cast<sig::all__dim*>(&all_dim_kernel));
    m.impl("all.dims", static_cast<sig::all__dims*>(&all_dims_kernel));
    m.impl("any", static_cast<sig::any*>(&any_kernel));
    m.impl("any.dim", static_cast<sig::any__dim*>(&any_dim_kernel));
    m.impl("any.dims", static_cast<sig::any__dims*>(&any_dims_kernel));
}

} // namespace npu
} // namespace tensorplay
