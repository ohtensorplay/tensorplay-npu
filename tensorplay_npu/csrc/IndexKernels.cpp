// Indexing, selection and scan operators: argmax/argmin, cumulative
// reductions, gather/scatter/index_select, sort/topk and gcd, through the
// Ascend operator library.

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "TypePromotion.h"
#include "Utils.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

int64_t axis_of(int64_t dim, int64_t rank) {
    const int64_t axis = dim < 0 ? dim + rank : dim;
    TP_CHECK(axis >= 0 && axis < rank, "dimension ", dim, " out of range for rank ", rank);
    return axis;
}

bool on_device(const Tensor& t) {
    return t.device().is_privateuse1() && t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

bool is_index_dtype(DType dtype) {
    return dtype == DType::Int64 || dtype == DType::Int32;
}

// The device copy of an operand that may be strided.
Tensor dense(const Tensor& t) { return t.is_contiguous() ? t : contiguous_on_device(t); }

// -- argmax / argmin --------------------------------------------------------

// Integer types the ordering operator reads, so an extreme-value index can
// come from a one-element top-k instead of the host.
inline bool topk_comparable(DType dtype) {
    return dtype == DType::Int8 || dtype == DType::UInt8 || dtype == DType::Int16 ||
           dtype == DType::Int32 || dtype == DType::Int64;
}

// The index of the extreme value through a one-element top-k.  The value
// order is identical to argmax/argmin; ties may name a later occurrence than
// the host would, which accelerators do not guarantee either.
Tensor arg_extreme_topk(const Tensor& self, std::optional<int64_t> dim, bool keepdim,
                        bool want_max) {
    static const OpApi api("aclnnTopk");
    if (!api.valid() || !on_device(self) || self.numel() == 0) {
        return want_max ? cpu_fallback::Kernel<"argmax", sig::argmax>::call(self, dim, keepdim)
                        : cpu_fallback::Kernel<"argmin", sig::argmin>::call(self, dim, keepdim);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    if (!dim.has_value()) {
        const Tensor flat = x.dim() == 1 ? x : x.view({x.numel()});
        Tensor values = empty_on({1}, x.dtype(), index);
        Tensor idx = empty_on({1}, DType::Int64, index);
        AclArgs args;
        const AclTensorRef xr = args.tensor(flat);
        const AclTensorRef vr = args.tensor(values);
        const AclTensorRef ir = args.tensor(idx);
        api.run(index, xr, int64_t(1), int64_t(0), want_max, true, vr, ir);
        return idx.view({});
    }
    const int64_t axis = axis_of(dim.value(), x.dim());
    std::vector<int64_t> k_shape = x.sizes().vec();
    k_shape[static_cast<size_t>(axis)] = 1;
    Tensor values = empty_on(k_shape, x.dtype(), index);
    Tensor idx = empty_on(k_shape, DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(idx);
    api.run(index, xr, int64_t(1), axis, want_max, true, vr, ir);
    if (keepdim) return idx;
    std::vector<int64_t> squeezed;
    squeezed.reserve(static_cast<size_t>(idx.dim() - 1));
    for (int64_t i = 0; i < idx.dim(); ++i) {
        if (i != axis) squeezed.push_back(idx.sizes()[static_cast<size_t>(i)]);
    }
    return idx.view(squeezed);
}

// Flattened or per-axis index of the first extreme value.  The operator
// reads FLOAT/FLOAT16; bfloat16 widens to float32 exactly.  Some builds also
// accept the integer types, so those try the operator first and drop to the
// one-element top-k if it refuses.
Tensor arg_extreme(const Tensor& self, std::optional<int64_t> dim, bool keepdim,
                   const OpApi& api, bool want_max) {
    const bool bfloat = self.dtype() == DType::BFloat16;
    const bool integer = topk_comparable(self.dtype());
    bool native = on_device(self) &&
                  (self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
                   bfloat || integer) &&
                  self.numel() > 0 && api.valid();
    if (native && dim.has_value()) {
        const int64_t axis = dim.value() < 0 ? dim.value() + self.dim() : dim.value();
        native = axis >= 0 && axis < self.dim();
    }
    if (!native) {
        if (integer) return arg_extreme_topk(self, dim, keepdim, want_max);
        return want_max
                   ? cpu_fallback::Kernel<"argmax", sig::argmax>::call(self, dim, keepdim)
                   : cpu_fallback::Kernel<"argmin", sig::argmin>::call(self, dim, keepdim);
    }
    const int index = index_of(self.device());
    const Tensor dense_self = dense(self);
    const Tensor x = bfloat ? cast_on_device(dense_self, DType::Float32) : dense_self;
    if (!dim.has_value()) {
        const Tensor flat = x.dim() == 1 ? x : x.view({x.numel()});
        Tensor out = empty_on({1}, DType::Int64, index);
        AclArgs args;
        const AclTensorRef xr = args.tensor(flat);
        const AclTensorRef or_ = args.tensor(out);
        try {
            api.run(index, xr, int64_t(0), false, or_);
        } catch (...) {
            if (integer) return arg_extreme_topk(self, dim, keepdim, want_max);
            throw;
        }
        return out.view({});
    }
    const int64_t axis = axis_of(dim.value(), x.dim());
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < x.dim(); ++i) {
        if (i == axis) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(x.sizes()[static_cast<size_t>(i)]);
        }
    }
    Tensor out = empty_on(out_shape, DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef or_ = args.tensor(out);
    try {
        api.run(index, xr, axis, keepdim, or_);
    } catch (...) {
        if (integer) return arg_extreme_topk(self, dim, keepdim, want_max);
        throw;
    }
    return out;
}

Tensor argmax_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    static const OpApi api("aclnnArgMax");
    return arg_extreme(self, dim, keepdim, api, true);
}

Tensor argmin_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    static const OpApi api("aclnnArgMin");
    return arg_extreme(self, dim, keepdim, api, false);
}

// -- cumulative scans -------------------------------------------------------

// Accumulation promotes integer inputs and bools to int64, as the front end
// documents for cumsum/cumprod when no dtype is named.
DType scan_dtype(const Tensor& self, std::optional<DType> dtype) {
    if (dtype.has_value() && dtype.value() != DType::Undefined) return dtype.value();
    if (isIntegralType(self.dtype(), /*includeBool=*/true)) return DType::Int64;
    return self.dtype();
}

Tensor cumsum_kernel(const Tensor& self, int64_t dim, std::optional<DType> dtype) {
    static const OpApi api("aclnnCumsum");
    const DType out_dtype = scan_dtype(self, dtype);
    aclDataType acl_out = ACL_DT_UNDEFINED;
    if (!on_device(self) || !api.valid() || self.numel() == 0 ||
        !acl_dtype_of(out_dtype, &acl_out)) {
        return cpu_fallback::Kernel<"cumsum", sig::cumsum>::call(self, dim, dtype);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) {
        return cpu_fallback::Kernel<"cumsum", sig::cumsum>::call(self, dim, dtype);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    Tensor out = empty_on(self.sizes().vec(), out_dtype, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef or_ = args.tensor(out);
    api.run(index, xr, axis, acl_out, or_);
    return out;
}

Tensor cumprod_kernel(const Tensor& self, int64_t dim, std::optional<DType> dtype) {
    static const OpApi api("aclnnCumprod");
    const DType out_dtype = scan_dtype(self, dtype);
    aclDataType acl_out = ACL_DT_UNDEFINED;
    if (!on_device(self) || !api.valid() || self.numel() == 0 ||
        !acl_dtype_of(out_dtype, &acl_out)) {
        return cpu_fallback::Kernel<"cumprod", sig::cumprod>::call(self, dim, dtype);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) {
        return cpu_fallback::Kernel<"cumprod", sig::cumprod>::call(self, dim, dtype);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    Tensor out = empty_on(self.sizes().vec(), out_dtype, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclScalarRef dimr = args.scalar(Scalar(axis), DType::Int32);
    const AclTensorRef or_ = args.tensor(out);
    api.run(index, xr, dimr, acl_out, or_);
    return out;
}

// The writing forms overwrite the operand with its own scan.  A named result
// type that differs from the operand cannot land in place, and integer or
// boolean operands widen their accumulation, so both cases stay on the host.
Tensor& cumsum__kernel(Tensor& self, int64_t dim, std::optional<DType> dtype) {
    if (!on_device(self) || self.numel() == 0 || scan_dtype(self, dtype) != self.dtype()) {
        return cpu_fallback::Kernel<"cumsum_", sig::cumsum_>::call(self, dim, dtype);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) {
        return cpu_fallback::Kernel<"cumsum_", sig::cumsum_>::call(self, dim, dtype);
    }
    // A scan reads every earlier element of the axis, so the result cannot
    // land over the operand it is still reading: the dense result is laid back
    // once the last prefix has been written.
    strided_copy(self, cumsum_kernel(self, dim, dtype));
    return self;
}

Tensor& cumprod__kernel(Tensor& self, int64_t dim, std::optional<DType> dtype) {
    static const OpApi api("aclnnInplaceCumprod");
    if (!on_device(self) || self.numel() == 0 || scan_dtype(self, dtype) != self.dtype() ||
        !api.valid() || has_negative_stride(self)) {
        return cpu_fallback::Kernel<"cumprod_", sig::cumprod_>::call(self, dim, dtype);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) {
        return cpu_fallback::Kernel<"cumprod_", sig::cumprod_>::call(self, dim, dtype);
    }
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef sr = args.tensor(self);
        api.run(index_of(self.device()), sr, args.scalar(Scalar(axis), DType::Int32));
        return self;
    }
    strided_copy(self, cumprod_kernel(self, dim, dtype));
    return self;
}

// The running extreme and its position, written into buffers the caller owns.
// The operator writes both planes itself, so a caller that already sized them
// like the input is served by the one launch instead of a result plus copies.
bool cum_extreme_into(const Tensor& self, int64_t dim, const OpApi& api, const Tensor& values,
                      const Tensor& indices) {
    if (!on_device(self) || !api.valid() || self.numel() == 0 || values.numel() == 0) return false;
    if (!values.device().is_privateuse1() || !indices.device().is_privateuse1()) return false;
    if (!values.is_contiguous() || !indices.is_contiguous()) return false;
    if (values.sizes().vec() != self.sizes().vec() ||
        indices.sizes().vec() != self.sizes().vec()) {
        return false;
    }
    if (values.dtype() != self.dtype() || indices.dtype() != DType::Int64) return false;
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) return false;
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(indices);
    api.run(index, xr, axis, vr, ir);
    return true;
}

std::tuple<Tensor, Tensor> cum_extreme(const Tensor& self, int64_t dim, const OpApi& api,
                                        bool want_max) {
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    const bool native = on_device(self) && api.valid() && self.numel() > 0 && axis >= 0 &&
                        axis < self.dim();
    if (!native) {
        return want_max ? cpu_fallback::Kernel<"cummax", sig::cummax>::call(self, dim)
                        : cpu_fallback::Kernel<"cummin", sig::cummin>::call(self, dim);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    Tensor values = empty_on(self.sizes().vec(), self.dtype(), index);
    Tensor indices = empty_on(self.sizes().vec(), DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(indices);
    api.run(index, xr, axis, vr, ir);
    return {values, indices};
}

std::tuple<Tensor, Tensor> cummax_kernel(const Tensor& self, int64_t dim) {
    static const OpApi api("aclnnCummax");
    return cum_extreme(self, dim, api, true);
}

std::tuple<Tensor, Tensor> cummin_kernel(const Tensor& self, int64_t dim) {
    static const OpApi api("aclnnCummin");
    return cum_extreme(self, dim, api, false);
}

// The logarithm of the sum of two exponentials, kept stable by factoring out
// the larger one: log(e^a + e^b) = max(a, b) + log1p(exp(-|a - b|)).  A pair
// that is minus infinity on both sides has no difference, so it keeps the
// maximum directly.
Tensor logaddexp_operand(const Tensor& a, const Tensor& b) {
    const Tensor top = Tensor::maximum(a, b);
    if (!top.device().is_privateuse1()) return Tensor();
    const Tensor merged = top.add(a.sub(b).abs().neg().exp().log1p());
    if (!merged.device().is_privateuse1()) return Tensor();
    return Tensor::where(top.eq(Scalar(-std::numeric_limits<double>::infinity())), top, merged);
}

// The logarithm of the running sum of exponentials.  Subtracting the largest
// entry of the run before exponentiation keeps every term at or below one, so
// the running sum cannot overflow; the shift is added back once at the end.
//   log(sum_{j<=i} e^{x_j}) = log(sum_{j<=i} e^{x_j - m}) + m
// A run that is minus infinity throughout would subtract infinity from
// infinity, so its shift is taken as zero, which leaves the answer at minus
// infinity.
Tensor logcumsumexp_kernel(const Tensor& self, int64_t dim, std::optional<DType> dtype) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"logcumsumexp", sig::logcumsumexp>::call(self, dim, dtype);
    };
    const DType requested = (dtype.has_value() && dtype.value() != DType::Undefined)
                                ? dtype.value()
                                : self.dtype();
    const bool floating = requested == DType::Float32 || requested == DType::Float64 ||
                          requested == DType::Float16 || requested == DType::BFloat16;
    if (!on_device(self) || !floating || self.dim() == 0 || self.numel() == 0 ||
        isComplexType(self.dtype())) {
        return host();
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) return host();
    const Tensor src = self.dtype() == requested ? self : cast_on_device(self, requested);
    if (!src.device().is_privateuse1()) return host();
    const DType compute = requested == DType::Float64 ? DType::Float64 : DType::Float32;
    Tensor out = compute_operand(src, compute);
    if (!out.device().is_privateuse1()) return host();
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const Tensor top = Tensor::amax(out, {axis}, true);
    const Tensor shift = Tensor::where(top.eq(Scalar(neg_inf)), Scalar(0.0), top);
    if (!shift.device().is_privateuse1()) return host();
    const Tensor shifted = out.sub(shift).exp().cumsum(axis).log().add(shift);
    if (!shifted.device().is_privateuse1()) return host();
    if (shifted.dtype() != requested) return cast_on_device(shifted, requested);
    return shifted;
}

// The writing forms hand the running extreme and its position to buffers the
// caller allocated; the scan itself is the same launch either way.
void cum_extreme_helper(const Tensor& self, Tensor& values, Tensor& indices, int64_t dim,
                        bool want_max) {
    static const OpApi max_api("aclnnCummax");
    static const OpApi min_api("aclnnCummin");
    const OpApi& api = want_max ? max_api : min_api;
    if (cum_extreme_into(self, dim, api, values, indices)) return;
    const std::tuple<Tensor, Tensor> result =
        want_max ? cummax_kernel(self, dim) : cummin_kernel(self, dim);
    strided_copy(values, std::get<0>(result));
    const Tensor& positions = std::get<1>(result);
    if (indices.dtype() == positions.dtype()) {
        strided_copy(indices, positions);
    } else {
        indices.copy_(positions);
    }
}

void cummax_helper_kernel(const Tensor& self, Tensor& values, Tensor& indices, int64_t dim) {
    cum_extreme_helper(self, values, indices, dim, true);
}

void cummin_helper_kernel(const Tensor& self, Tensor& values, Tensor& indices, int64_t dim) {
    cum_extreme_helper(self, values, indices, dim, false);
}

Tensor gather_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
    static const OpApi api("aclnnGather");
    const bool native = on_device(self) && on_device(index) && api.valid() &&
                        is_index_dtype(index.dtype()) && self.dim() == index.dim() &&
                        self.dim() > 0 && self.numel() > 0;
    if (!native) {
        return cpu_fallback::Kernel<"gather", sig::gather>::call(self, dim, index);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) {
        return cpu_fallback::Kernel<"gather", sig::gather>::call(self, dim, index);
    }
    const int i = index_of(self.device());
    const Tensor x = dense(self);
    const Tensor idx = dense(index);
    Tensor out = empty_on(index.sizes().vec(), self.dtype(), i);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef or_ = args.tensor(out);
    api.run(i, xr, axis, ir, or_);
    return out;
}

Tensor index_select_kernel(const Tensor& self, int64_t dim, const Tensor& index) {
    static const OpApi api("aclnnIndexSelect");
    const bool native = on_device(self) && on_device(index) && api.valid() &&
                        is_index_dtype(index.dtype()) && (index.dim() == 0 || index.dim() == 1) &&
                        self.dim() > 0;
    if (!native) {
        return cpu_fallback::Kernel<"index_select", sig::index_select>::call(self, dim, index);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) {
        return cpu_fallback::Kernel<"index_select", sig::index_select>::call(self, dim, index);
    }
    const int i = index_of(self.device());
    const Tensor x = dense(self);
    const Tensor idx = dense(index);
    std::vector<int64_t> shape = self.sizes().vec();
    shape[static_cast<size_t>(axis)] = index.dim() == 0 ? 1 : index.numel();
    Tensor out = empty_on(shape, self.dtype(), i);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef or_ = args.tensor(out);
    api.run(i, xr, axis, ir, or_);
    return out;
}

bool native_scatter(const Tensor& self, const Tensor& index, const Tensor& src) {
    return on_device(self) && on_device(index) && on_device(src) &&
           is_index_dtype(index.dtype()) && self.dtype() == src.dtype() &&
           self.dim() == index.dim() && self.dim() == src.dim() && self.dim() > 0;
}

Tensor scatter_impl(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src,
                    int64_t reduce, bool add) {
    static const OpApi api("aclnnScatter");
    if (!native_scatter(self, index, src) || !api.valid()) {
        return add ? cpu_fallback::Kernel<"scatter_add", sig::scatter_add>::call(self, dim, index,
                                                                                  src)
                   : cpu_fallback::Kernel<"scatter.src", sig::scatter__src>::call(self, dim, index,
                                                                                  src);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) {
        return add ? cpu_fallback::Kernel<"scatter_add", sig::scatter_add>::call(self, dim, index,
                                                                                  src)
                   : cpu_fallback::Kernel<"scatter.src", sig::scatter__src>::call(self, dim, index,
                                                                                  src);
    }
    const int i = index_of(self.device());
    const Tensor base = dense(self);
    const Tensor idx = dense(index);
    const Tensor source = dense(src);
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), i);
    AclArgs args;
    const AclTensorRef br = args.tensor(base);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef sr = args.tensor(source);
    const AclTensorRef or_ = args.tensor(out);
    api.run(i, br, axis, ir, sr, reduce, or_);
    return out;
}

Tensor scatter_src_kernel(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    return scatter_impl(self, dim, index, src, 0, false);
}

Tensor scatter_value_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                            const Scalar& value) {
    static const OpApi api("aclnnScatterValue");
    if (!on_device(self) || !on_device(index) || !api.valid() || !is_index_dtype(index.dtype()) ||
        self.dim() != index.dim() || self.dim() == 0) {
        return cpu_fallback::Kernel<"scatter.value", sig::scatter__value>::call(self, dim, index,
                                                                                value);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) {
        return cpu_fallback::Kernel<"scatter.value", sig::scatter__value>::call(self, dim, index,
                                                                                value);
    }
    const int i = index_of(self.device());
    const Tensor base = dense(self);
    const Tensor idx = dense(index);
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), i);
    AclArgs args;
    const AclTensorRef br = args.tensor(base);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef or_ = args.tensor(out);
    api.run(i, br, axis, ir, args.scalar(value, self.dtype()), int64_t(0), or_);
    return out;
}

Tensor scatter_add_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                          const Tensor& src) {
    return scatter_impl(self, dim, index, src, 1, true);
}

// The plain writing forms compute the scattered result and lay it over the
// operand, which keeps its storage and layout.
// The writing forms name the operand as the destination, so one launch of the
// library operator does the whole job: no result buffer, no copy back.
bool scatter_target(const Tensor& self, const Tensor& index) {
    return on_device(self) && self.is_contiguous() && on_device(index) &&
           is_index_dtype(index.dtype()) && self.dim() == index.dim() && self.dim() > 0;
}

int64_t scatter_axis(const Tensor& self, int64_t dim) {
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    return (axis < 0 || axis >= self.dim()) ? -1 : axis;
}

Tensor& scatter_src__kernel(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    if (self.numel() == 0) return self;
    static const OpApi api("aclnnInplaceScatter");
    const int64_t axis = scatter_axis(self, dim);
    if (!api.valid() || axis < 0 || !scatter_target(self, index) || !on_device(src) ||
        self.dtype() != src.dtype()) {
        Tensor out = scatter_src_kernel(self, dim, index, src);
        strided_copy(self, out);
        return self;
    }
    const int i = index_of(self.device());
    const Tensor idx = dense(index);
    const Tensor source = dense(src);
    AclArgs args;
    const AclTensorRef br = args.tensor(self);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef sr = args.tensor(source);
    api.run(i, br, axis, ir, sr, int64_t(0));
    return self;
}

Tensor& scatter_value__kernel(Tensor& self, int64_t dim, const Tensor& index,
                              const Scalar& value) {
    if (self.numel() == 0) return self;
    static const OpApi api("aclnnInplaceScatterValue");
    const int64_t axis = scatter_axis(self, dim);
    if (!api.valid() || axis < 0 || !scatter_target(self, index)) {
        Tensor out = scatter_value_kernel(self, dim, index, value);
        strided_copy(self, out);
        return self;
    }
    const int i = index_of(self.device());
    const Tensor idx = dense(index);
    AclArgs args;
    const AclTensorRef br = args.tensor(self);
    const AclTensorRef ir = args.tensor(idx);
    api.run(i, br, axis, ir, args.scalar(value, self.dtype()), int64_t(0));
    return self;
}

Tensor& scatter_add__kernel(Tensor& self, int64_t dim, const Tensor& index,
                            const Tensor& src) {
    if (self.numel() == 0) return self;
    static const OpApi api("aclnnScatterAdd");
    const int64_t axis = scatter_axis(self, dim);
    if (!api.valid() || axis < 0 || !scatter_target(self, index) || !on_device(src) ||
        self.dtype() != src.dtype()) {
        Tensor out = scatter_add_kernel(self, dim, index, src);
        strided_copy(self, out);
        return self;
    }
    const int i = index_of(self.device());
    const Tensor idx = dense(index);
    const Tensor source = dense(src);
    AclArgs args;
    const AclTensorRef br = args.tensor(self);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef sr = args.tensor(source);
    const AclTensorRef or_ = args.tensor(self);
    api.run(i, br, axis, ir, sr, or_);
    return self;
}

// ``scatter_reduce`` with the original values included: the operator's own
// reduce codes cover sums and products; amax/amin have no dimensional form in
// the library, so the host implementation handles them.
bool scatter_reduce_native(const Tensor& self, int64_t dim, const Tensor& index,
                           const Tensor& src, const std::string& reduce, bool include_self) {
    static const OpApi api("aclnnScatter");
    const bool mode = reduce == "sum" || reduce == "prod";
    if (!(include_self && mode && native_scatter(self, index, src) && api.valid())) return false;
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    return self.dim() > 0 && axis >= 0 && axis < self.dim();
}

Tensor scatter_reduce_impl(const Tensor& self, int64_t dim, const Tensor& index,
                           const Tensor& src, const std::string& reduce, bool include_self,
                           bool two) {
    static const OpApi api("aclnnScatter");
    int64_t mode = -1;
    if (reduce == "sum") mode = 1;
    else if (reduce == "prod") mode = 2;
    if (!scatter_reduce_native(self, dim, index, src, reduce, include_self)) {
        return two ? cpu_fallback::Kernel<"scatter_reduce.two", sig::scatter_reduce__two>::call(
                         self, dim, index, src, reduce, include_self)
                   : cpu_fallback::Kernel<"scatter_reduce", sig::scatter_reduce>::call(
                         self, dim, index, src, reduce, include_self);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    const int i = index_of(self.device());
    const Tensor base = dense(self);
    const Tensor idx = dense(index);
    const Tensor source = dense(src);
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), i);
    AclArgs args;
    const AclTensorRef br = args.tensor(base);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef sr = args.tensor(source);
    const AclTensorRef or_ = args.tensor(out);
    api.run(i, br, axis, ir, sr, mode, or_);
    return out;
}

Tensor scatter_reduce_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                             const Tensor& src, const std::string& reduce, bool include_self) {
    return scatter_reduce_impl(self, dim, index, src, reduce, include_self, false);
}

Tensor scatter_reduce_two_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                                 const Tensor& src, const std::string& reduce,
                                 bool include_self) {
    return scatter_reduce_impl(self, dim, index, src, reduce, include_self, true);
}

Tensor& scatter_reduce_two__kernel(Tensor& self, int64_t dim, const Tensor& index,
                                   const Tensor& src, const std::string& reduce,
                                   bool include_self) {
    if (self.numel() == 0) return self;
    Tensor out = scatter_reduce_two_kernel(self, dim, index, src, reduce, include_self);
    if (scatter_reduce_native(self, dim, index, src, reduce, include_self)) {
        strided_copy(self, out);
        return self;
    }
    // The host implementation rebuilt the whole result from a host copy, so it
    // lands with one host-to-device transfer.  Overwriting through a queued
    // device-to-device copy instead would make the next host read wait a full
    // completion round trip for it.
    const Tensor host = out.to(Device(DeviceType::CPU));
    if (self.is_contiguous() && host.is_contiguous()) {
        copy_to_device(bytes_of(self), bytes_of(host),
                       static_cast<size_t>(self.numel()) * elementSize(self.dtype()),
                       index_of(self.device()));
    } else {
        self.copy_(host);
    }
    return self;
}

// -- gcd --------------------------------------------------------------------

Tensor gcd_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi api("aclnnGcd");
    // The operator works on whole numbers; the widest one is the type integer
    // arithmetic arrives in, so it is part of the supported set.
    const bool native = on_device(self) && on_device(other) && api.valid() &&
                        self.dtype() == other.dtype() &&
                        (self.dtype() == DType::Int8 || self.dtype() == DType::Int16 ||
                         self.dtype() == DType::Int32 || self.dtype() == DType::Int64);
    if (!native) {
        return cpu_fallback::Kernel<"gcd", sig::gcd>::call(self, other);
    }
    // Broadcast to the result shape the front end expects.
    std::vector<int64_t> shape = self.sizes().vec();
    const auto& os = other.sizes();
    if (os.size() > shape.size()) shape.insert(shape.begin(), os.size() - shape.size(), 1);
    const size_t offset = shape.size() - os.size();
    for (size_t i = 0; i < os.size(); ++i) {
        const size_t j = offset + i;
        if (shape[j] != os[i]) {
            if (shape[j] == 1) {
                shape[j] = os[i];
            } else if (os[i] != 1) {
                return cpu_fallback::Kernel<"gcd", sig::gcd>::call(self, other);
            }
        }
    }
    const int i = index_of(self.device());
    const Tensor a = dense(self);
    const Tensor b = dense(other);
    Tensor out = empty_on(shape, self.dtype(), i);
    AclArgs args;
    const AclTensorRef ar = args.tensor(a);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef or_ = args.tensor(out);
    api.run(i, ar, br, or_);
    return out;
}

// -- take -------------------------------------------------------------------

// ``take`` reads a flattened operand at the element offsets in ``index``; the
// result has the index's shape.  The flattening is the operator's business,
// so the operand is handed over as-is.
bool is_native_index_value_dtype(DType dtype) {
    return is_native_float(dtype) || dtype == DType::Int64 || dtype == DType::Int32 ||
           dtype == DType::Int16 || dtype == DType::Int8 || dtype == DType::UInt8 ||
           dtype == DType::Bool;
}

Tensor take_kernel(const Tensor& self, const Tensor& index) {
    static const OpApi api("aclnnTake");
    const bool native = on_device(self) && on_device(index) && is_index_dtype(index.dtype()) &&
                        is_native_index_value_dtype(self.dtype()) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"take", sig::take>::call(self, index);
    }
    const int i = index_of(self.device());
    Tensor out = empty_on(index.sizes().vec(), self.dtype(), i);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(dense(self));
    const AclTensorRef ir = args.tensor(dense(index));
    const AclTensorRef outr = args.tensor(out);
    api.run(i, xr, ir, outr);
    return out;
}

// -- index_copy -------------------------------------------------------------

bool index_copy_operands(const Tensor& self, const Tensor& index, const Tensor& source) {
    return on_device(self) && on_device(index) && on_device(source) &&
           is_index_dtype(index.dtype()) && index.dim() == 1 &&
           self.dtype() == source.dtype() && is_native_index_value_dtype(self.dtype()) &&
           self.dim() >= 1 && self.dim() <= kMaxAclDims && source.dim() == self.dim();
}

std::optional<int64_t> index_copy_axis(const Tensor& self, int64_t dim, const Tensor& index,
                                       const Tensor& source) {
    int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) return std::nullopt;
    if (index.numel() != source.sizes()[static_cast<size_t>(axis)]) return std::nullopt;
    return axis;
}

Tensor index_copy_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                         const Tensor& source) {
    static const OpApi api("aclnnIndexCopy");
    if (!index_copy_operands(self, index, source) || !api.valid()) {
        return cpu_fallback::Kernel<"index_copy", sig::index_copy>::call(self, dim, index,
                                                                          source);
    }
    const std::optional<int64_t> axis = index_copy_axis(self, dim, index, source);
    if (!axis.has_value()) {
        return cpu_fallback::Kernel<"index_copy", sig::index_copy>::call(self, dim, index,
                                                                          source);
    }
    const int i = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), i);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(dense(self));
    const AclTensorRef ir = args.tensor(dense(index));
    const AclTensorRef srcr = args.tensor(dense(source));
    const AclTensorRef outr = args.tensor(out);
    api.run(i, sr, *axis, ir, srcr, outr);
    return out;
}

Tensor& index_copy__kernel(Tensor& self, int64_t dim, const Tensor& index,
                           const Tensor& source) {
    static const OpApi api("aclnnInplaceIndexCopy");
    const std::optional<int64_t> axis = index_copy_operands(self, index, source)
                                            ? index_copy_axis(self, dim, index, source)
                                            : std::nullopt;
    if (!axis.has_value() || !api.valid()) {
        return cpu_fallback::Kernel<"index_copy_", sig::index_copy_>::call(self, dim, index,
                                                                           source);
    }
    if (self.is_contiguous()) {
        if (self.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef ir = args.tensor(dense(index));
        const AclTensorRef srcr = args.tensor(dense(source));
        api.run(index_of(self.device()), selfr, *axis, ir, srcr);
        return self;
    }
    strided_copy(self, index_copy_kernel(self, dim, index, source));
    return self;
}

// -- sort / topk ------------------------------------------------------------

bool sortable(DType dtype) {
    return dtype == DType::Float16 || dtype == DType::Float32 || dtype == DType::Int8 ||
           dtype == DType::Int16 || dtype == DType::Int32 || dtype == DType::Int64 ||
           dtype == DType::UInt8;
}

std::tuple<Tensor, Tensor> sort_impl(const Tensor& self, int64_t dim, bool descending,
                                     bool stable) {
    static const OpApi api("aclnnSort");
    const bool bfloat = self.dtype() == DType::BFloat16;
    bool native = on_device(self) && api.valid() &&
                  (sortable(self.dtype()) || bfloat) && self.numel() > 0;
    if (native) {
        const int64_t axis = dim < 0 ? dim + self.dim() : dim;
        native = axis >= 0 && axis < self.dim();
    }
    if (!native) {
        return stable
                   ? cpu_fallback::Kernel<"sort.stable", sig::sort__stable>::call(
                         self, std::optional<bool>(true), dim, descending)
                   : cpu_fallback::Kernel<"sort", sig::sort>::call(self, dim, descending);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    const int i = index_of(self.device());
    const Tensor dense_self = dense(self);
    const Tensor x = bfloat ? cast_on_device(dense_self, DType::Float32) : dense_self;
    Tensor values = empty_on(self.sizes().vec(), bfloat ? DType::Float32 : self.dtype(), i);
    Tensor indices = empty_on(self.sizes().vec(), DType::Int64, i);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(indices);
    api.run(i, xr, stable, axis, descending, vr, ir);
    if (bfloat) values = cast_on_device(values, DType::BFloat16);
    return {values, indices};
}

std::tuple<Tensor, Tensor> sort_kernel(const Tensor& self, int64_t dim, bool descending) {
    return sort_impl(self, dim, descending, false);
}

std::tuple<Tensor, Tensor> sort_stable_kernel(const Tensor& self, std::optional<bool> stable,
                                              int64_t dim, bool descending) {
    return sort_impl(self, dim, descending, stable.value_or(false));
}

std::tuple<Tensor, Tensor> topk_kernel(const Tensor& self, int64_t k, int64_t dim, bool largest,
                                       bool sorted, int64_t impl) {
    static const OpApi api("aclnnTopk");
    const bool bfloat = self.dtype() == DType::BFloat16;
    bool native = on_device(self) && api.valid() && self.numel() > 0 && k >= 0 &&
                  (bfloat || sortable(self.dtype()));
    if (native) {
        const int64_t axis = dim < 0 ? dim + self.dim() : dim;
        native = axis >= 0 && axis < self.dim() && k <= self.sizes()[static_cast<size_t>(axis)];
    }
    if (!native) {
        return cpu_fallback::Kernel<"topk", sig::topk>::call(self, k, dim, largest, sorted, impl);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    const int i = index_of(self.device());
    const Tensor dense_self = dense(self);
    const Tensor x = bfloat ? cast_on_device(dense_self, DType::Float32) : dense_self;
    std::vector<int64_t> shape = self.sizes().vec();
    shape[static_cast<size_t>(axis)] = k;
    Tensor values = empty_on(shape, bfloat ? DType::Float32 : self.dtype(), i);
    Tensor indices = empty_on(shape, DType::Int64, i);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(indices);
    api.run(i, xr, k, axis, largest, sorted, vr, ir);
    if (bfloat) values = cast_on_device(values, DType::BFloat16);
    return {values, indices};
}

// In place, the result must land in the operand's own shape: the second
// operand broadcasts against it rather than the other way round.
// gcd writes each element from the same position of both operands, so the
// destination may be the first operand itself: one launch, no staging copy.
bool gcd_into(const Tensor& a, const Tensor& b, const Tensor& out) {
    static const OpApi api("aclnnGcd");
    if (!api.valid() || !a.device().is_privateuse1() || !b.device().is_privateuse1() ||
        !out.device().is_privateuse1() || a.dtype() != b.dtype() || a.dtype() != out.dtype()) {
        return false;
    }
    const int index = index_of(a.device());
    AclArgs args;
    const AclTensorRef ar = args.tensor(a);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef or_ = args.tensor(out);
    api.run(index, ar, br, or_);
    return true;
}

Tensor& gcd__kernel(Tensor& self, const Tensor& other) {
    const bool native = on_device(self) && on_device(other) && self.dtype() == other.dtype() &&
                        (self.dtype() == DType::Int8 || self.dtype() == DType::Int16 ||
                         self.dtype() == DType::Int32 || self.dtype() == DType::Int64) &&
                        broadcast_shapes(self.sizes().vec(), other.sizes().vec()) ==
                            self.sizes().vec();
    if (!native) {
        return cpu_fallback::Kernel<"gcd_", sig::gcd_>::call(self, other);
    }
    if (self.numel() == 0) return self;
    if (self.is_contiguous() && gcd_into(self, dense(other), self)) return self;
    strided_copy(self, gcd_kernel(self, other));
    return self;
}


// -- lcm --------------------------------------------------------------------

// The least common multiple is defined so that the product agrees with the gcd:
//   lcm(a, b) = |a / gcd(a, b) * b|
// over the integers only.  A common factor of zero folds to one before the
// division, which answers zero for a pair of zeros.
Tensor lcm_kernel(const Tensor& self, const Tensor& other) {
    static const OpApi gcd_api("aclnnGcd");
    static const OpApi clamp_api("aclnnClampMin");
    static const OpApi div_api("aclnnDiv");
    static const OpApi mul_api("aclnnMul");
    static const OpApi abs_api("aclnnAbs");
    const bool native = on_device(self) && on_device(other) &&
                        gcd_api.valid() && clamp_api.valid() && div_api.valid() &&
                        mul_api.valid() && abs_api.valid() &&
                        self.dtype() == other.dtype() &&
                        (self.dtype() == DType::Int32 || self.dtype() == DType::Int16);
    if (!native) {
        return cpu_fallback::Kernel<"lcm", sig::lcm>::call(self, other);
    }
    // Broadcast to the result shape the front end expects.
    std::vector<int64_t> shape = self.sizes().vec();
    const auto& os = other.sizes();
    if (os.size() > shape.size()) shape.insert(shape.begin(), os.size() - shape.size(), 1);
    const size_t offset = shape.size() - os.size();
    for (size_t i = 0; i < os.size(); ++i) {
        const size_t j = offset + i;
        if (shape[j] != os[i]) {
            if (shape[j] == 1) {
                shape[j] = os[i];
            } else if (os[i] != 1) {
                return cpu_fallback::Kernel<"lcm", sig::lcm>::call(self, other);
            }
        }
    }
    const int i = index_of(self.device());
    const DType dtype = self.dtype();
    const Tensor a = dense(self);
    const Tensor b = dense(other);
    Tensor g = empty_on(shape, dtype, i);
    {
        AclArgs args;
        const AclTensorRef ar = args.tensor(a);
        const AclTensorRef br = args.tensor(b);
        const AclTensorRef gr = args.tensor(g);
        gcd_api.run(i, ar, br, gr);
    }
    Tensor gs = empty_on(shape, dtype, i);
    {
        AclArgs args;
        const AclTensorRef gr = args.tensor(g);
        const AclScalarRef one = args.scalar(Scalar(1), dtype);
        const AclTensorRef gsr = args.tensor(gs);
        clamp_api.run(i, gr, one, gsr);
    }
    Tensor q = empty_on(shape, dtype, i);
    {
        AclArgs args;
        const AclTensorRef ar = args.tensor(a);
        const AclTensorRef gsr = args.tensor(gs);
        const AclTensorRef qr = args.tensor(q);
        div_api.run(i, ar, gsr, qr);
    }
    Tensor m = empty_on(shape, dtype, i);
    {
        AclArgs args;
        const AclTensorRef qr = args.tensor(q);
        const AclTensorRef br = args.tensor(b);
        const AclTensorRef mr = args.tensor(m);
        mul_api.run(i, qr, br, mr);
    }
    Tensor out = empty_on(shape, dtype, i);
    {
        AclArgs args;
        const AclTensorRef mr = args.tensor(m);
        const AclTensorRef outr = args.tensor(out);
        abs_api.run(i, mr, outr);
    }
    return out;
}

Tensor& lcm__kernel(Tensor& self, const Tensor& other) {
    const bool native = on_device(self) && on_device(other) &&
                        self.dtype() == other.dtype() &&
                        (self.dtype() == DType::Int32 || self.dtype() == DType::Int16) &&
                        broadcast_shapes(self.sizes().vec(), other.sizes().vec()) ==
                            self.sizes().vec();
    if (!native) {
        return cpu_fallback::Kernel<"lcm_", sig::lcm_>::call(self, other);
    }
    if (self.numel() == 0) return self;
    strided_copy(self, lcm_kernel(self, other));
    return self;
}

// -- argsort ----------------------------------------------------------------

// The positions that would sort each row, without producing the sorted values
// themselves.  The operator answers directly, so the values of the sort path
// are never materialised.
Tensor argsort_kernel(const Tensor& self, int64_t dim, bool descending) {
    static const OpApi api("aclnnArgsort");
    const bool bfloat = self.dtype() == DType::BFloat16;
    bool native = on_device(self) && api.valid() && self.numel() > 0 &&
                  (bfloat || sortable(self.dtype()));
    if (native) {
        const int64_t axis = dim < 0 ? dim + self.dim() : dim;
        native = axis >= 0 && axis < self.dim();
    }
    if (!native) {
        return cpu_fallback::Kernel<"argsort", sig::argsort>::call(self, dim, descending);
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    const int i = index_of(self.device());
    const Tensor dense_self = dense(self);
    const Tensor x = bfloat ? cast_on_device(dense_self, DType::Float32) : dense_self;
    Tensor indices = empty_on(self.sizes().vec(), DType::Int64, i);
    if (indices.numel() == 0) return indices;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef ir = args.tensor(indices);
    api.run(i, xr, axis, descending, ir);
    return indices;
}

// -- cat --------------------------------------------------------------------

// ``cat`` takes a variable number of operands through ``aclTensorList``.  A
// one-element zero-width operand contributes nothing; the device operator
// rejects a zero-width element, so those operands are skipped here.  Mixed
// dtypes are promoted on-device so AMP workloads never bounce to CPU.
Tensor cat_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
    static const OpApi api("aclnnCat");
    bool native = api.valid() && !tensors.empty();
    for (const Tensor& t : tensors) {
        if (!on_device(t) || !t.device().is_privateuse1()) native = false;
    }
    if (!native) return cpu_fallback::Kernel<"cat", sig::cat>::call(tensors, dim);

    DType dtype = tensors[0].dtype();
    for (const Tensor& t : tensors) {
        dtype = promoteTypes(dtype, t.dtype());
    }
    aclDataType acl_dt = ACL_DT_UNDEFINED;
    if (!acl_dtype_of(dtype, &acl_dt)) {
        return cpu_fallback::Kernel<"cat", sig::cat>::call(tensors, dim);
    }

    std::vector<Tensor> operands;
    operands.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        if (t.dim() == 1 && t.sizes()[0] == 0) continue;
        if (t.dim() == 0) {
            return cpu_fallback::Kernel<"cat", sig::cat>::call(tensors, dim);
        }
        operands.push_back(t);
    }
    if (operands.empty()) {
        const int index = index_of(tensors[0].device());
        return empty_on({0}, dtype, index);
    }

    const int64_t rank = operands[0].dim();
    const int64_t axis = dim < 0 ? dim + rank : dim;
    if (axis < 0 || axis >= rank) {
        return cpu_fallback::Kernel<"cat", sig::cat>::call(tensors, dim);
    }
    std::vector<int64_t> shape = operands[0].sizes().vec();
    int64_t width = 0;
    for (const Tensor& t : operands) {
        if (t.dim() != rank) {
            return cpu_fallback::Kernel<"cat", sig::cat>::call(tensors, dim);
        }
        for (int64_t d = 0; d < rank; ++d) {
            if (d != axis && t.sizes()[static_cast<size_t>(d)] != shape[static_cast<size_t>(d)]) {
                return cpu_fallback::Kernel<"cat", sig::cat>::call(tensors, dim);
            }
        }
        width += t.sizes()[static_cast<size_t>(axis)];
    }
    shape[static_cast<size_t>(axis)] = width;

    const int index = index_of(operands[0].device());
    std::vector<Tensor> dense_operands;
    dense_operands.reserve(operands.size());
    for (const Tensor& t : operands) {
        dense_operands.push_back(dense(t.dtype() == dtype ? t : cast_on_device(t, dtype)));
    }
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorListRef list = args.tensor_list(dense_operands);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, list, axis, outr);
    return out;
}

// The two legacy spellings of concatenation take the same operands and the
// same axis as the current one, so they share its kernel.
Tensor concat_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
    return cat_kernel(tensors, dim);
}

Tensor concatenate_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
    return cat_kernel(tensors, dim);
}

// -- index_add --------------------------------------------------------------

bool native_index_add(const Tensor& self, const Tensor& index, const Tensor& source) {
    if (!on_device(self) || !on_device(index) || !on_device(source) ||
        !is_index_dtype(index.dtype()) || index.dim() > 1 || self.dim() == 0 ||
        self.dtype() != source.dtype()) {
        return false;
    }
    if (source.dim() == 0) return false;
    if (source.dim() != self.dim()) return false;
    return true;
}

Tensor index_add_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                        const Tensor& source) {
    static const OpApi api("aclnnIndexAdd");
    const int64_t axis = self.dim() == 0 ? 0 : (dim < 0 ? dim + self.dim() : dim);
    bool native = native_index_add(self, index, source) && api.valid() && axis >= 0 &&
                  axis < self.dim();
    if (native) {
        std::vector<int64_t> self_shape = self.sizes().vec();
        std::vector<int64_t> source_shape = source.sizes().vec();
        self_shape.erase(self_shape.begin() + axis);
        source_shape.erase(source_shape.begin() + axis);
        native = self_shape == source_shape;
    }
    if (!native) {
        return cpu_fallback::Kernel<"index_add", sig::index_add>::call(self, dim, index, source);
    }
    const int i = index_of(self.device());
    const Tensor base = dense(self);
    const Tensor idx = dense(index);
    const Tensor src = dense(source);
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), i);
    strided_copy(out, base);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef or_ = args.tensor(out);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef sr = args.tensor(src);
    api.run(i, or_, axis, ir, sr, args.scalar(Scalar(1), self.dtype()), or_);
    return out;
}

// The in-place form updates an already-dense operand directly.
Tensor& index_add_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                 const Tensor& source) {
    static const OpApi api("aclnnIndexAdd");
    const int64_t axis = self.dim() == 0 ? 0 : (dim < 0 ? dim + self.dim() : dim);
    bool native = native_index_add(self, index, source) && api.valid() && axis >= 0 &&
                  axis < self.dim() && self.is_contiguous();
    if (native) {
        std::vector<int64_t> self_shape = self.sizes().vec();
        std::vector<int64_t> source_shape = source.sizes().vec();
        self_shape.erase(self_shape.begin() + axis);
        source_shape.erase(source_shape.begin() + axis);
        native = self_shape == source_shape;
    }
    if (!native) {
        return cpu_fallback::Kernel<"index_add_", sig::index_add_>::call(self, dim, index, source);
    }
    const int i = index_of(self.device());
    const Tensor idx = dense(index);
    const Tensor src = dense(source);
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef sr_ = args.tensor(self);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef srcr = args.tensor(src);
    api.run(i, sr_, axis, ir, srcr, args.scalar(Scalar(1), self.dtype()), sr_);
    return self;
}

// -- index.Tensor (advanced integer indexing via aclnnIndex) ----------------

bool index_tensor_operands(const Tensor& self,
                           const std::vector<std::optional<Tensor>>& indices) {
    if (!self.device().is_privateuse1() || self.dim() > kMaxAclDims ||
        has_negative_stride(self)) {
        return false;
    }
    aclDataType dt = ACL_DT_UNDEFINED;
    if (!acl_dtype_of(self.dtype(), &dt)) return false;
    if (indices.size() > static_cast<size_t>(self.dim())) return false;
    for (const std::optional<Tensor>& index : indices) {
        if (index.has_value() && index->defined()) {
            if (!is_index_dtype(index->dtype()) || index->dim() > kMaxAclDims ||
                has_negative_stride(*index)) {
                return false;
            }
        }
    }
    return true;
}

std::optional<Tensor> index_tensor_native(const Tensor& self,
                                          const std::vector<std::optional<Tensor>>& indices) {
    static const OpApi api("aclnnIndex");
    if (!index_tensor_operands(self, indices) || !api.valid()) return std::nullopt;

    const int dev = index_of(self.device());
    int64_t last_defined = -1;
    int64_t first_defined = -1;
    int64_t defined_count = 0;
    bool contiguous_subspace = true;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (indices[i].has_value() && indices[i]->defined()) {
            if (first_defined < 0) first_defined = static_cast<int64_t>(i);
            if (last_defined >= 0 && static_cast<int64_t>(i) != last_defined + 1) {
                contiguous_subspace = false;
            }
            last_defined = static_cast<int64_t>(i);
            ++defined_count;
        }
    }
    if (defined_count == 0) {
        Tensor out = empty_on(self.sizes().vec(), self.dtype(), dev);
        if (out.numel() > 0) strided_copy(out, self);
        return out;
    }

    // Reorder non-adjacent indexed dims to the front.
    Tensor source = self;
    std::vector<std::optional<Tensor>> work_indices = indices;
    int64_t before = first_defined;
    if (!contiguous_subspace) {
        std::vector<int64_t> perm;
        perm.reserve(static_cast<size_t>(self.dim()));
        std::vector<std::optional<Tensor>> reordered;
        reordered.reserve(static_cast<size_t>(defined_count));
        for (size_t d = 0; d < indices.size(); ++d) {
            if (indices[d].has_value() && indices[d]->defined()) {
                perm.push_back(static_cast<int64_t>(d));
                reordered.push_back(indices[d]);
            }
        }
        for (int64_t d = 0; d < self.dim(); ++d) {
            const bool is_def = static_cast<size_t>(d) < indices.size() &&
                                indices[static_cast<size_t>(d)].has_value() &&
                                indices[static_cast<size_t>(d)]->defined();
            if (!is_def) perm.push_back(d);
        }
        source = self.permute(perm);
        work_indices = std::move(reordered);
        before = 0;
        last_defined = defined_count - 1;
    } else {
        work_indices.resize(static_cast<size_t>(last_defined) + 1);
    }

    // Compute broadcast shape of all defined index tensors.
    std::vector<int64_t> replacement;
    bool has_rep = false;
    for (const auto& opt : work_indices) {
        if (!opt.has_value() || !opt->defined()) continue;
        if (!has_rep) {
            replacement = opt->sizes().vec();
            has_rep = true;
        } else {
            replacement = broadcast_shapes(replacement, opt->sizes().vec());
        }
    }

    std::vector<int64_t> out_shape = source.sizes().vec();
    out_shape.erase(out_shape.begin() + before, out_shape.begin() + before + defined_count);
    out_shape.insert(out_shape.begin() + before, replacement.begin(), replacement.end());
    if (out_shape.size() > kMaxAclDims) return std::nullopt;

    Tensor out = empty_on(out_shape, source.dtype(), dev);
    if (out.numel() == 0) return out;

    // Build aclTensorList with empty Int64 placeholders for leading None slices.
    std::vector<Tensor> operands;
    operands.reserve(work_indices.size());
    for (const auto& opt : work_indices) {
        if (opt.has_value() && opt->defined()) {
            operands.push_back(dense(*opt));
        } else {
            operands.push_back(empty_on({0}, DType::Int64, dev));
        }
    }

    const Tensor src_dense = dense(source);
    AclArgs args;
    const AclTensorRef srcr = args.tensor(src_dense);
    const AclTensorListRef list = args.tensor_list(operands);
    const AclTensorRef outr = args.tensor(out);
    api.run(dev, srcr, list, outr);
    return out;
}

Tensor index_tensor_kernel(const Tensor& self,
                           const std::vector<std::optional<Tensor>>& indices) {
    if (auto r = index_tensor_native(self, indices)) return *r;
    return cpu_fallback::Kernel<"index.Tensor", sig::index__Tensor>::call(self, indices);
}

Tensor& index_tensor_out_kernel(const Tensor& self,
                                const std::vector<std::optional<Tensor>>& indices, Tensor& out) {
    if (out.device().is_privateuse1()) {
        if (auto r = index_tensor_native(self, indices)) {
            if (out.sizes().vec() != r->sizes().vec()) {
                out.resize_(r->sizes().vec());
            }
            if (out.numel() > 0) {
                if (out.dtype() == r->dtype()) {
                    strided_copy(out, *r);
                } else {
                    strided_copy(out, cast_on_device(*r, out.dtype()));
                }
            }
            return out;
        }
    }
    return cpu_fallback::Kernel<"index.Tensor_out", sig::index__Tensor_out>::call(self, indices,
                                                                                  out);
}

// -- index_put --------------------------------------------------------------

// The device operator writes through a tensor list in place; the out-of-place
// form starts from a dense copy of ``self``.  Undefined entries stand for full
// slices and are materialised as empty placeholders, exactly as the reference
// backend does, with trailing ones dropped.
bool index_put_operands(const Tensor& self, const std::vector<std::optional<Tensor>>& indices,
                        const Tensor& values) {
    if (!self.device().is_privateuse1() || self.dim() > kMaxAclDims ||
        has_negative_stride(self)) {
        return false;
    }
    for (const std::optional<Tensor>& index : indices) {
        if (index.has_value() && index->defined()) {
            if (!is_index_dtype(index->dtype()) || index->dim() > kMaxAclDims ||
                has_negative_stride(*index)) {
                return false;
            }
        }
    }
    return values.dim() <= kMaxAclDims && !has_negative_stride(values);
}

// A dense device copy of an operand that may live on the host or be strided.
Tensor as_device(const Tensor& t, int index) {
    return t.device().is_privateuse1() ? dense(t) : t.to(Device(DeviceType::PrivateUse1, index));
}

bool launch_index_put(Tensor& self, const std::vector<std::optional<Tensor>>& indices,
                      const Tensor& values, bool accumulate, const OpApi& api,
                      bool unsafe = false) {
    const int index = index_of(self.device());
    std::vector<Tensor> operands;
    operands.reserve(indices.size());
    int64_t last_defined = -1;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (indices[i].has_value() && indices[i]->defined()) {
            operands.push_back(as_device(*indices[i], index));
            last_defined = static_cast<int64_t>(i);
        } else {
            operands.push_back(empty_on({0}, self.dtype(), index));
        }
    }
    // Trailing full slices are redundant and the operator mishandles their
    // placeholder; an all-full-slice list is left untouched.
    if (last_defined >= 0) operands.resize(static_cast<size_t>(last_defined) + 1);
    const Tensor value = compute_operand(as_device(values, index), self.dtype());
    if (self.numel() == 0 || value.numel() == 0) return true;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorListRef list = args.tensor_list(operands);
    const AclTensorRef valr = args.tensor(value);
    api.run(index, selfr, list, valr, accumulate, unsafe);
    return true;
}

Tensor index_put_kernel(const Tensor& self, const std::vector<std::optional<Tensor>>& indices,
                        const Tensor& values, bool accumulate) {
    static const OpApi api("aclnnIndexPutImpl");
    if (!index_put_operands(self, indices, values) || !api.valid()) {
        return cpu_fallback::Kernel<"index_put", sig::index_put>::call(self, indices, values,
                                                                       accumulate);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (self.numel() > 0) strided_copy(out, dense(self));
    if (!launch_index_put(out, indices, values, accumulate, api)) {
        return cpu_fallback::Kernel<"index_put", sig::index_put>::call(self, indices, values,
                                                                       accumulate);
    }
    return out;
}

Tensor& index_put__kernel(Tensor& self, const std::vector<std::optional<Tensor>>& indices,
                          const Tensor& values, bool accumulate) {
    static const OpApi api("aclnnIndexPutImpl");
    if (!index_put_operands(self, indices, values) || !api.valid()) {
        return cpu_fallback::Kernel<"index_put_", sig::index_put_>::call(self, indices, values,
                                                                         accumulate);
    }
    if (self.is_contiguous()) {
        launch_index_put(self, indices, values, accumulate, api);
        return self;
    }
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index_of(self.device()));
    strided_copy(out, self);
    if (!launch_index_put(out, indices, values, accumulate, api)) {
        return cpu_fallback::Kernel<"index_put_", sig::index_put_>::call(self, indices, values,
                                                                         accumulate);
    }
    strided_copy(self, out);
    return self;
}

// The same write-through, with the caller stating that every index is already
// inside its bounds; the flag only selects the unchecked path.
Tensor& index_put_impl__kernel(Tensor& self, const std::vector<std::optional<Tensor>>& indices,
                               const Tensor& values, bool accumulate, bool unsafe) {
    static const OpApi api("aclnnIndexPutImpl");
    if (!index_put_operands(self, indices, values) || !api.valid()) {
        return cpu_fallback::Kernel<"_index_put_impl_", sig::_index_put_impl_>::call(
            self, indices, values, accumulate, unsafe);
    }
    if (self.is_contiguous()) {
        launch_index_put(self, indices, values, accumulate, api, unsafe);
        return self;
    }
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index_of(self.device()));
    strided_copy(out, self);
    launch_index_put(out, indices, values, accumulate, api, unsafe);
    strided_copy(self, out);
    return self;
}

// -- index_fill -------------------------------------------------------------

// ``index_fill`` writes one value into every slice named by ``index`` along
// ``dim``.  The device operator takes the value as a scalar, so a one-element
// tensor is read back before the launch.
Scalar scalar_of_tensor(const Tensor& t) {
    if (!t.device().is_privateuse1()) return t.item();
    const Tensor packed = contiguous_on_device(t);
    const size_t nbytes = static_cast<size_t>(packed.numel()) * elementSize(packed.dtype());
    Tensor host = Tensor(Storage(nbytes), packed.sizes().vec(), packed.dtype());
    copy_to_host(bytes_of(host), bytes_of(packed), nbytes, index_of(packed.device()));
    return host.item();
}

bool native_index_fill(const Tensor& self, const Tensor& index, int64_t axis) {
    return on_device(self) && on_device(index) && is_index_dtype(index.dtype()) &&
           index.dim() <= 1 && self.dim() > 0 && axis >= 0 && axis < self.dim();
}

// ``index_fill`` and its ``int`` spelling name the same fill, so both
// registrations below share these kernels.
Tensor index_fill_scalar_out_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                                    const Scalar& value) {
    static const OpApi api("aclnnIndexFill");
    const int64_t axis = self.dim() == 0 ? 0 : (dim < 0 ? dim + self.dim() : dim);
    if (!native_index_fill(self, index, axis) || !api.valid()) {
        return cpu_fallback::Kernel<"index_fill.Scalar", sig::index_fill__Scalar>::call(
            self, dim, index, value);
    }
    const int i = index_of(self.device());
    const Tensor base = dense(self);
    const Tensor idx = dense(index);
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), i);
    strided_copy(out, base);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(base);
    const AclTensorRef ir = args.tensor(idx);
    const AclTensorRef outr = args.tensor(out);
    api.run(i, selfr, axis, ir, args.scalar(value, self.dtype()), outr);
    return out;
}

Tensor index_fill_tensor_out_kernel(const Tensor& self, int64_t dim, const Tensor& index,
                                    const Tensor& value) {
    return index_fill_scalar_out_kernel(self, dim, index, scalar_of_tensor(value));
}

Tensor& index_fill_scalar_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                         const Scalar& value) {
    static const OpApi api("aclnnInplaceIndexFill");
    const int64_t axis = self.dim() == 0 ? 0 : (dim < 0 ? dim + self.dim() : dim);
    if (!native_index_fill(self, index, axis) || !api.valid() || !self.is_contiguous()) {
        return cpu_fallback::Kernel<"index_fill_.Scalar", sig::index_fill___Scalar>::call(
            self, dim, index, value);
    }
    const int i = index_of(self.device());
    const Tensor idx = dense(index);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef ir = args.tensor(idx);
    api.run(i, selfr, axis, ir, args.scalar(value, self.dtype()));
    return self;
}

Tensor& index_fill_tensor_inplace_kernel(Tensor& self, int64_t dim, const Tensor& index,
                                         const Tensor& value) {
    return index_fill_scalar_inplace_kernel(self, dim, index, scalar_of_tensor(value));
}

// -- searchsorted -----------------------------------------------------------

bool searchsorted_dtype(DType dtype) {
    return dtype == DType::Float16 || dtype == DType::Float32 || dtype == DType::Int8 ||
           dtype == DType::Int16 || dtype == DType::Int32 || dtype == DType::Int64 ||
           dtype == DType::UInt8;
}

bool searchsorted_side_ok(bool right, const std::optional<std::string>& side) {
    if (!side.has_value()) return true;
    if (*side != "left" && *side != "right") return false;
    // The two spellings may not name opposite sides.
    return !right || *side == "right";
}

bool searchsorted_side_right(bool right, const std::optional<std::string>& side) {
    return side.has_value() ? *side == "right" : right;
}

// The sorted axis is the innermost one, so either the sequence is a single
// line, or the search values carry the same leading axes as the sequence;
// their last axis may differ in both cases.
bool searchsorted_shape_ok(const Tensor& sorted_sequence, const Tensor& self) {
    if (sorted_sequence.dim() == 1) return true;
    if (sorted_sequence.dim() != self.dim()) return false;
    for (int64_t d = 0; d + 1 < sorted_sequence.dim(); ++d) {
        if (sorted_sequence.sizes()[static_cast<size_t>(d)] !=
            self.sizes()[static_cast<size_t>(d)]) {
            return false;
        }
    }
    return true;
}

bool searchsorted_ready(const Tensor& sorted_sequence, const Tensor& self,
                        bool right, const std::optional<std::string>& side,
                        const std::optional<Tensor>& sorter) {
    if (!on_device(sorted_sequence) || !on_device(self) ||
        !searchsorted_dtype(sorted_sequence.dtype()) ||
        sorted_sequence.dtype() != self.dtype() || sorted_sequence.dim() < 1 ||
        !searchsorted_shape_ok(sorted_sequence, self) ||
        !searchsorted_side_ok(right, side)) {
        return false;
    }
    if (sorter.has_value() && (sorter->dtype() != DType::Int64 ||
                               !on_device(*sorter) || sorter->numel() == 0)) {
        return false;
    }
    return true;
}

Tensor searchsorted_tensor_kernel(const Tensor& sorted_sequence, const Tensor& self,
                                  bool out_int32, bool right,
                                  const std::optional<std::string>& side,
                                  const std::optional<Tensor>& sorter) {
    static const OpApi api("aclnnSearchSorted");
    if (!api.valid() || !searchsorted_ready(sorted_sequence, self, right, side, sorter)) {
        return cpu_fallback::Kernel<"searchsorted.Tensor", sig::searchsorted__Tensor>::call(
            sorted_sequence, self, out_int32, right, side, sorter);
    }
    const int i = index_of(self.device());
    const DType out_dtype = out_int32 ? DType::Int32 : DType::Int64;
    Tensor out = empty_on(self.sizes().vec(), out_dtype, i);
    if (self.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef seqr = args.tensor(sorted_sequence);
    const AclTensorRef selfr = args.tensor(self);
    const AclMaybeTensorRef sorterr = args.maybe_tensor(sorter);
    const AclTensorRef outr = args.tensor(out);
    api.run(i, seqr, selfr, out_int32, searchsorted_side_right(right, side), sorterr, outr);
    return out;
}

Tensor searchsorted_scalar_kernel(const Tensor& sorted_sequence, const Scalar& self,
                                  bool out_int32, bool right,
                                  const std::optional<std::string>& side,
                                  const std::optional<Tensor>& sorter) {
    static const OpApi api("aclnnSearchSorteds");
    const bool ready =
        on_device(sorted_sequence) && searchsorted_dtype(sorted_sequence.dtype()) &&
        sorted_sequence.dim() >= 1 && searchsorted_side_ok(right, side) &&
        (!sorter.has_value() || (sorter->dtype() == DType::Int64 && on_device(*sorter) &&
                                 sorter->numel() > 0));
    if (!api.valid() || !ready) {
        return cpu_fallback::Kernel<"searchsorted.Scalar", sig::searchsorted__Scalar>::call(
            sorted_sequence, self, out_int32, right, side, sorter);
    }
    const int i = index_of(sorted_sequence.device());
    const DType out_dtype = out_int32 ? DType::Int32 : DType::Int64;
    Tensor out = empty_on({1}, out_dtype, i);
    AclArgs args;
    const AclTensorRef seqr = args.tensor(sorted_sequence);
    const AclScalarRef selfr = args.scalar(self, sorted_sequence.dtype());
    const AclMaybeTensorRef sorterr = args.maybe_tensor(sorter);
    const AclTensorRef outr = args.tensor(out);
    api.run(i, seqr, selfr, out_int32, searchsorted_side_right(right, side), sorterr, outr);
    return out.view({});
}

// -- bucketize ---------------------------------------------------------------

// The bucket index of each value in a single sorted line of boundaries; the
// line is the search sequence of the sorted search above.
bool bucketize_ready(const Tensor& boundaries) {
    return on_device(boundaries) && boundaries.dim() == 1 &&
           searchsorted_dtype(boundaries.dtype());
}

Tensor bucketize_tensor_kernel(const Tensor& self, const Tensor& boundaries, bool out_int32,
                               bool right) {
    static const OpApi api("aclnnSearchSorted");
    const bool native = api.valid() && bucketize_ready(boundaries) && on_device(self) &&
                        self.dtype() == boundaries.dtype();
    if (!native) {
        return cpu_fallback::Kernel<"bucketize.Tensor", sig::bucketize__Tensor>::call(
            self, boundaries, out_int32, right);
    }
    return searchsorted_tensor_kernel(boundaries, self, out_int32, right, std::nullopt,
                                      std::nullopt);
}

Tensor bucketize_scalar_kernel(const Scalar& self, const Tensor& boundaries, bool out_int32,
                               bool right) {
    static const OpApi api("aclnnSearchSorteds");
    const bool native = api.valid() && bucketize_ready(boundaries);
    if (!native) {
        return cpu_fallback::Kernel<"bucketize.Scalar", sig::bucketize__Scalar>::call(
            self, boundaries, out_int32, right);
    }
    return searchsorted_scalar_kernel(boundaries, self, out_int32, right, std::nullopt,
                                      std::nullopt);
}

// -- repeat interleave -------------------------------------------------------

// The index of the block each output position copies from: the total of the
// counts is what the length depends on, so that total comes back to the host,
// and the block boundaries then answer the rest on the device.
Tensor repeat_interleave_indices_kernel(const Tensor& repeats,
                                        ::std::optional<int64_t> output_size) {
    auto host = [&] {
        return cpu_fallback::Kernel<"repeat_interleave.Tensor",
                                    sig::repeat_interleave__Tensor>::call(repeats, output_size);
    };
    if (!on_device(repeats) || repeats.dim() != 1 || !is_index_dtype(repeats.dtype())) {
        return host();
    }
    const int index = index_of(repeats.device());
    if (repeats.numel() == 0) return empty_on({0}, repeats.dtype(), index);
    const Tensor counts = cast_on_device(repeats, DType::Int64);
    if (counts.min().item().to<int64_t>() < 0) {
        TP_THROW(RuntimeError, "repeats can not be negative");
    }
    const int64_t required = counts.sum().item().to<int64_t>();
    TP_CHECK(output_size.value_or(required) == required,
             "allocated size does not match required size");
    if (required == 0) return empty_on({0}, repeats.dtype(), index);
    const Tensor boundaries = counts.cumsum(0);
    const Tensor positions = Tensor::arange(Scalar(int64_t(0)), Scalar(required),
                                            Scalar(int64_t(1)), DType::Int64, repeats.device());
    // The first boundary strictly above a position is the block it belongs
    // to, which is the index repeated there.
    const Tensor owner = searchsorted_tensor_kernel(boundaries, positions, false, true,
                                                   std::nullopt, std::nullopt);
    return cast_on_device(owner, repeats.dtype());
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUIndexKernels) {
    m.impl("argmax", static_cast<sig::argmax*>(&argmax_kernel));
    m.impl("argmin", static_cast<sig::argmin*>(&argmin_kernel));
    m.impl("cumsum", static_cast<sig::cumsum*>(&cumsum_kernel));
    m.impl("cumprod", static_cast<sig::cumprod*>(&cumprod_kernel));
    m.impl("cumsum_", static_cast<sig::cumsum_*>(&cumsum__kernel));
    m.impl("cumprod_", static_cast<sig::cumprod_*>(&cumprod__kernel));
    m.impl("cummax", static_cast<sig::cummax*>(&cummax_kernel));
    m.impl("cummin", static_cast<sig::cummin*>(&cummin_kernel));
    m.impl("logcumsumexp", static_cast<sig::logcumsumexp*>(&logcumsumexp_kernel));
    m.impl("_cummax_helper", static_cast<sig::_cummax_helper*>(&cummax_helper_kernel));
    m.impl("_cummin_helper", static_cast<sig::_cummin_helper*>(&cummin_helper_kernel));
    m.impl("gather", static_cast<sig::gather*>(&gather_kernel));
    m.impl("index_select", static_cast<sig::index_select*>(&index_select_kernel));
    m.impl("index_add", static_cast<sig::index_add*>(&index_add_kernel));
    m.impl("index_add_", static_cast<sig::index_add_*>(&index_add_inplace_kernel));
    m.impl("index_fill.Scalar", static_cast<sig::index_fill__Scalar*>(&index_fill_scalar_out_kernel));
    m.impl("index_fill.Tensor", static_cast<sig::index_fill__Tensor*>(&index_fill_tensor_out_kernel));
    m.impl("index_fill_.Scalar",
           static_cast<sig::index_fill___Scalar*>(&index_fill_scalar_inplace_kernel));
    m.impl("index_fill_.Tensor",
           static_cast<sig::index_fill___Tensor*>(&index_fill_tensor_inplace_kernel));
    m.impl("index_fill.int_Scalar",
           static_cast<sig::index_fill__int_Scalar*>(&index_fill_scalar_out_kernel));
    m.impl("index_fill.int_Tensor",
           static_cast<sig::index_fill__int_Tensor*>(&index_fill_tensor_out_kernel));
    m.impl("index_fill_.int_Scalar",
           static_cast<sig::index_fill___int_Scalar*>(&index_fill_scalar_inplace_kernel));
    m.impl("index_fill_.int_Tensor",
           static_cast<sig::index_fill___int_Tensor*>(&index_fill_tensor_inplace_kernel));
    m.impl("cat", static_cast<sig::cat*>(&cat_kernel));
    m.impl("scatter.src", static_cast<sig::scatter__src*>(&scatter_src_kernel));
    m.impl("scatter.value", static_cast<sig::scatter__value*>(&scatter_value_kernel));
    m.impl("scatter_.src", static_cast<sig::scatter___src*>(&scatter_src__kernel));
    m.impl("scatter_.value", static_cast<sig::scatter___value*>(&scatter_value__kernel));
    m.impl("scatter_add", static_cast<sig::scatter_add*>(&scatter_add_kernel));
    m.impl("scatter_add_", static_cast<sig::scatter_add_*>(&scatter_add__kernel));
    m.impl("scatter_reduce", static_cast<sig::scatter_reduce*>(&scatter_reduce_kernel));
    m.impl("scatter_reduce.two",
           static_cast<sig::scatter_reduce__two*>(&scatter_reduce_two_kernel));
    m.impl("scatter_reduce_.two",
           static_cast<sig::scatter_reduce___two*>(&scatter_reduce_two__kernel));
    m.impl("gcd", static_cast<sig::gcd*>(&gcd_kernel));
    m.impl("gcd_", static_cast<sig::gcd_*>(&gcd__kernel));
    m.impl("lcm", static_cast<sig::lcm*>(&lcm_kernel));
    m.impl("lcm_", static_cast<sig::lcm_*>(&lcm__kernel));
    m.impl("argsort", static_cast<sig::argsort*>(&argsort_kernel));
    m.impl("concat", static_cast<sig::concat*>(&concat_kernel));
    m.impl("concatenate", static_cast<sig::concatenate*>(&concatenate_kernel));
    m.impl("sort", static_cast<sig::sort*>(&sort_kernel));
    m.impl("sort.stable", static_cast<sig::sort__stable*>(&sort_stable_kernel));
    m.impl("searchsorted.Tensor",
           static_cast<sig::searchsorted__Tensor*>(&searchsorted_tensor_kernel));
    m.impl("searchsorted.Scalar",
           static_cast<sig::searchsorted__Scalar*>(&searchsorted_scalar_kernel));
    m.impl("repeat_interleave.Tensor",
           static_cast<sig::repeat_interleave__Tensor*>(&repeat_interleave_indices_kernel));
    m.impl("bucketize.Tensor", static_cast<sig::bucketize__Tensor*>(&bucketize_tensor_kernel));
    m.impl("bucketize.Scalar", static_cast<sig::bucketize__Scalar*>(&bucketize_scalar_kernel));
    m.impl("topk", static_cast<sig::topk*>(&topk_kernel));
    m.impl("take", static_cast<sig::take*>(&take_kernel));
    m.impl("index_copy", static_cast<sig::index_copy*>(&index_copy_kernel));
    m.impl("index_copy_", static_cast<sig::index_copy_*>(&index_copy__kernel));
    m.impl("index.Tensor", static_cast<sig::index__Tensor*>(&index_tensor_kernel));
    m.impl("index.Tensor_out", static_cast<sig::index__Tensor_out*>(&index_tensor_out_kernel));
    m.impl("index_put", static_cast<sig::index_put*>(&index_put_kernel));
    m.impl("index_put_", static_cast<sig::index_put_*>(&index_put__kernel));
    m.impl("_index_put_impl_", static_cast<sig::_index_put_impl_*>(&index_put_impl__kernel));
}

} // namespace npu
} // namespace tensorplay