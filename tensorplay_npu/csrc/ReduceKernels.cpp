// Reductions (sum, mean) and softmax / log-softmax with their backward
// kernels, through the Ascend operator library.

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
#include "Utils.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

Tensor dense(const Tensor& t) { return t.is_contiguous() ? t : contiguous_on_device(t); }

const OpApi& sum_api() {
    static const OpApi api("aclnnReduceSum");
    return api;
}

const OpApi& mean_api() {
    static const OpApi api("aclnnMean");
    return api;
}

const OpApi& nansum_api() {
    static const OpApi api("aclnnReduceNansum");
    return api;
}

const OpApi& softmax_api() {
    static const OpApi api("aclnnSoftmax");
    return api;
}

const OpApi& log_softmax_api() {
    static const OpApi api("aclnnLogSoftmax");
    return api;
}

const OpApi& softmax_backward_api() {
    static const OpApi api("aclnnSoftmaxBackward");
    return api;
}

const OpApi& log_softmax_backward_api() {
    static const OpApi api("aclnnLogSoftmaxBackward");
    return api;
}

const OpApi& max_api() {
    static const OpApi api("aclnnMax");
    return api;
}
const OpApi& min_api() {
    static const OpApi api("aclnnMin");
    return api;
}
const OpApi& max_dim_api() {
    static const OpApi api("aclnnMaxDim");
    return api;
}
const OpApi& min_dim_api() {
    static const OpApi api("aclnnMinDim");
    return api;
}
const OpApi& prod_api() {
    static const OpApi api("aclnnProd");
    return api;
}
const OpApi& prod_dim_api() {
    static const OpApi api("aclnnProdDim");
    return api;
}
const OpApi& var_api() {
    static const OpApi api("aclnnVar");
    return api;
}
const OpApi& std_api() {
    static const OpApi api("aclnnStd");
    return api;
}
const OpApi& var_mean_api() {
    static const OpApi api("aclnnVarMean");
    return api;
}
const OpApi& std_mean_api() {
    static const OpApi api("aclnnStdMeanCorrection");
    return api;
}
const OpApi& aminmax_api() {
    static const OpApi api("aclnnAminmax");
    return api;
}
const OpApi& logsumexp_api() {
    static const OpApi api("aclnnLogSumExp");
    return api;
}

// The dtype a reduction produces: the requested one, or the input's with
// integer inputs widening to a 64-bit count.
DType reduce_out_dtype(const Tensor& self, DType requested) {
    if (requested != DType::Undefined) return requested;
    if (isIntegralType(self.dtype(), /*includeBool=*/true)) return DType::Int64;
    return self.dtype();
}

bool is_native_sum_dtype(DType dtype) {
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
        case DType::Bool:
            return true;
        default:
            return false;
    }
}

bool native_sum(const Tensor& self, DType out_dtype) {
    return self.device().is_privateuse1() && self.dim() <= kMaxAclDims &&
           is_native_sum_dtype(self.dtype()) && is_native_sum_dtype(out_dtype) &&
           out_dtype != DType::Bool && !has_negative_stride(self) && sum_api().valid();
}

bool native_reduce(const Tensor& self, DType out_dtype, const OpApi& api) {
    return self.device().is_privateuse1() && self.dim() <= kMaxAclDims &&
           is_native_float(self.dtype()) && is_native_float(out_dtype) &&
           self.numel() > 0 && !has_negative_stride(self) && api.valid();
}

bool native_reduce_numeric(const Tensor& self, DType out_dtype, const OpApi& api) {
    return self.device().is_privateuse1() && self.dim() <= kMaxAclDims &&
           is_native_sum_dtype(self.dtype()) && is_native_sum_dtype(out_dtype) &&
           self.numel() > 0 && !has_negative_stride(self) && api.valid();
}

// ``Nansum`` skips the not-a-number elements instead of carrying them
// through the fold.
enum class ReduceMode { Sum, Mean, Nansum };

// Reduce ``self`` over ``dims`` (all when empty) into ``out_dtype``; ``Mean``
// divides by the number of reduced elements.  The operator reads the
// operand and produces the requested type; the reduced axes stay size one
// for it and are viewed away afterwards.
Tensor reduced(const Tensor& self, DType out_dtype, std::vector<int64_t> dims, bool keepdim,
               ReduceMode mode) {
    const int index = index_of(self.device());
    const Tensor& x = self;
    const int64_t nd = x.dim();
    if (nd == 0) {
        // A single element: the reduction only converts the type.
        for (int64_t d : dims) {
            TP_CHECK(d == 0 || d == -1, "reduction: dimension ", d,
                     " out of range for a 0-d tensor");
        }
        Tensor out = x.dtype() == out_dtype ? empty_on({}, out_dtype, index)
                                            : cast_on_device(x, out_dtype);
        if (x.dtype() == out_dtype) strided_copy(out, x);
        return keepdim ? out.view({1}) : out;
    }
    if (dims.empty()) {
        dims.resize(static_cast<size_t>(nd));
        for (int64_t i = 0; i < nd; ++i) dims[static_cast<size_t>(i)] = i;
    }
    std::vector<bool> reduced_axis(static_cast<size_t>(nd), false);
    for (int64_t d : dims) {
        if (d < 0) d += nd;
        TP_CHECK(d >= 0 && d < nd, "reduction: dimension ", d, " out of range for rank ", nd);
        reduced_axis[static_cast<size_t>(d)] = true;
    }
    std::vector<int64_t> axes;
    std::vector<int64_t> keep_shape = x.sizes().vec();
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (reduced_axis[static_cast<size_t>(i)]) {
            axes.push_back(i);
            keep_shape[static_cast<size_t>(i)] = 1;
            if (keepdim) final_shape.push_back(1);
        } else {
            final_shape.push_back(x.sizes()[static_cast<size_t>(i)]);
        }
    }
    Tensor out = empty_on(keep_shape, out_dtype, index);
    if (x.numel() == 0) {
        if (out.numel() > 0) out.zero_();
        return keepdim ? out : out.view(final_shape);
    }
    // Cast narrow integer / bool inputs to the target accumulation dtype when
    // reducing integers so aclnnReduceSum runs uniformly across all integer
    // and boolean mask types.
    const Tensor src =
        (mode == ReduceMode::Sum &&
         (x.dtype() == DType::Bool ||
          (isIntegralType(x.dtype(), false) && x.dtype() != out_dtype)))
            ? cast_on_device(x, out_dtype)
            : x;
    aclDataType acl_out = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(out_dtype, &acl_out), "reduction: no device element type for the result");
    AclArgs args;
    const AclTensorRef xr = args.tensor(src);
    const AclIntArrayRef dimsr = args.ints(axes);
    const AclTensorRef outr = args.tensor(out);
    const OpApi& api = mode == ReduceMode::Mean
                            ? mean_api()
                            : (mode == ReduceMode::Nansum ? nansum_api() : sum_api());
    api.run(index, xr, dimsr, true, acl_out, outr);
    return keepdim ? out : out.view(final_shape);
}

Tensor sum_kernel(const Tensor& self, DType dtype) {
    const DType out = reduce_out_dtype(self, dtype);
    if (!native_sum(self, out)) {
        return cpu_fallback::Kernel<"sum", sig::sum>::call(self, dtype);
    }
    return reduced(self, out, {}, false, ReduceMode::Sum);
}

Tensor sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
                      DType dtype) {
    const DType out = reduce_out_dtype(self, dtype);
    if (!native_sum(self, out)) {
        return cpu_fallback::Kernel<"sum.dim_IntList", sig::sum__dim_IntList>::call(self, dim,
                                                                                   keepdim, dtype);
    }
    return reduced(self, out, dim, keepdim, ReduceMode::Sum);
}

Tensor mean_kernel(const Tensor& self, DType dtype) {
    const DType out = reduce_out_dtype(self, dtype);
    if (!native_reduce(self, out, mean_api())) {
        return cpu_fallback::Kernel<"mean", sig::mean>::call(self, dtype);
    }
    return reduced(self, out, {}, false, ReduceMode::Mean);
}

Tensor mean_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
                       DType dtype) {
    const DType out = reduce_out_dtype(self, dtype);
    // No axis named leaves the divisor one, which is a plain total.
    const ReduceMode mode = dim.empty() ? ReduceMode::Sum : ReduceMode::Mean;
    if (!native_reduce(self, out, mode == ReduceMode::Mean ? mean_api() : sum_api())) {
        return cpu_fallback::Kernel<"mean.dim", sig::mean__dim>::call(self, dim, keepdim, dtype);
    }
    return reduced(self, out, dim, keepdim, mode);
}

Tensor nansum_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    const DType out = reduce_out_dtype(self, DType::Undefined);
    if (!native_reduce(self, out, nansum_api())) {
        return cpu_fallback::Kernel<"nansum", sig::nansum>::call(self, dim, keepdim);
    }
    return reduced(self, out, dim, keepdim, ReduceMode::Nansum);
}

// -- nanmean ----------------------------------------------------------------

// Half-wide floats reduce in their own lane after widening to float32, which
// is the accumulation type the device operators take.
bool is_narrow_float(DType dtype) {
    return dtype == DType::Float16 || dtype == DType::BFloat16;
}

// The mean over the elements that are not NaN: the NaN-skipping sum divided by
// the number of entries that survived it, and an all-NaN slice answers NaN.
// The count is accumulated in the same floating lane as the sum, so the two
// reductions share a type and no integer reduction is involved.
Tensor nanmean_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim,
                      std::optional<DType> dtype) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"nanmean", sig::nanmean>::call(self, dim, keepdim, dtype);
    };
    const DType acc =
        dtype.value_or(is_narrow_float(self.dtype()) ? DType::Float32 : self.dtype());
    const bool native = self.device().is_privateuse1() && is_native_float(self.dtype()) &&
                        is_native_float(acc) && self.numel() > 0 &&
                        self.dim() <= kMaxAclDims && !has_negative_stride(self);
    if (!native) return host();
    std::vector<int64_t> dims;
    if (dim) {
        if (*dim < -self.dim() || *dim >= self.dim()) return host();
        dims.push_back(*dim);
    } else {
        for (int64_t d = 0; d < self.dim(); ++d) dims.push_back(d);
    }
    const Tensor x = compute_operand(self, acc);
    const Tensor total = x.nansum(dims, keepdim);
    const Tensor present = cast_on_device(x.isnan().logical_not(), acc);
    const Tensor count = present.sum(dims, keepdim, acc);
    const Tensor quot = total.div(count);
    // A slice that held only NaN entries has a zero denominator, which the
    // quotient above turned into not-a-number already; the fill keeps that
    // answer explicit for lanes the division may have left alone.
    const Tensor filled =
        quot.masked_fill(count.eq(Scalar(0.0)), Scalar(std::numeric_limits<double>::quiet_NaN()));
    const DType out = dtype.value_or(self.dtype());
    return filled.dtype() == out ? filled : cast_on_device(filled, out);
}

int64_t softmax_axis(const Tensor& self, int64_t dim) {
    const int64_t nd = self.dim() == 0 ? 1 : self.dim();
    const int64_t axis = dim < 0 ? dim + nd : dim;
    TP_CHECK(axis >= 0 && axis < nd, "softmax: dimension ", dim, " out of range for rank ",
             self.dim());
    return axis;
}

bool native_softmax(const Tensor& self) {
    return self.device().is_privateuse1() && is_native_float(self.dtype()) &&
           self.dim() <= kMaxAclDims && !has_negative_stride(self);
}

Tensor softmax_forward(const Tensor& self, int64_t dim, const OpApi& api) {
    const int index = index_of(self.device());
    const Tensor x = compute_operand(self, self.dtype());
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, softmax_axis(self, dim), outr);
    return out;
}

Tensor softmax_kernel(const Tensor& self, int64_t dim, bool half_to_float) {
    if (half_to_float || !native_softmax(self) || !softmax_api().valid()) {
        return cpu_fallback::Kernel<"_softmax", sig::_softmax>::call(self, dim, half_to_float);
    }
    return softmax_forward(self, dim, softmax_api());
}

Tensor log_softmax_kernel(const Tensor& self, int64_t dim, bool half_to_float) {
    if (half_to_float || !native_softmax(self) || !log_softmax_api().valid()) {
        return cpu_fallback::Kernel<"_log_softmax", sig::_log_softmax>::call(self, dim,
                                                                             half_to_float);
    }
    return softmax_forward(self, dim, log_softmax_api());
}

// The dtype-taking entry point shares the operator body: a requested result
// type is reached by converting the operand first, exactly as the value
// semantics of the operator describe.
Tensor softmax_dtype_kernel(const Tensor& self, int64_t dim, DType dtype) {
    const DType out = dtype == DType::Undefined ? self.dtype() : dtype;
    if (!native_softmax(self) || !is_native_float(out) || !softmax_api().valid()) {
        return cpu_fallback::Kernel<"softmax", sig::softmax>::call(self, dim, dtype);
    }
    const Tensor src = out == self.dtype() ? self : self.to(out);
    return softmax_forward(src, dim, softmax_api());
}

Tensor log_softmax_dtype_kernel(const Tensor& self, int64_t dim, DType dtype) {
    const DType out = dtype == DType::Undefined ? self.dtype() : dtype;
    if (!native_softmax(self) || !is_native_float(out) || !log_softmax_api().valid()) {
        return cpu_fallback::Kernel<"log_softmax", sig::log_softmax>::call(self, dim, dtype);
    }
    const Tensor src = out == self.dtype() ? self : self.to(out);
    return softmax_forward(src, dim, log_softmax_api());
}

bool native_softmax_backward(const Tensor& grad_output, const Tensor& output, DType input_dtype) {
    return grad_output.device().is_privateuse1() && output.device().is_privateuse1() &&
           is_native_float(grad_output.dtype()) && output.dtype() == grad_output.dtype() &&
           input_dtype == grad_output.dtype() &&
           grad_output.sizes().vec() == output.sizes().vec() &&
           grad_output.dim() <= kMaxAclDims && !has_negative_stride(grad_output) &&
           !has_negative_stride(output);
}

Tensor softmax_backward(const Tensor& grad_output, const Tensor& output, int64_t dim,
                        const OpApi& api) {
    const int index = index_of(grad_output.device());
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    const Tensor y = compute_operand(output, grad_output.dtype());
    Tensor dx = empty_on(dy.sizes().vec(), dy.dtype(), index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef yr = args.tensor(y);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, yr, softmax_axis(grad_output, dim), dxr);
    return dx;
}

Tensor softmax_backward_kernel(const Tensor& grad_output, const Tensor& output, int64_t dim,
                               DType input_dtype) {
    if (!native_softmax_backward(grad_output, output, input_dtype) ||
        !softmax_backward_api().valid()) {
        return cpu_fallback::Kernel<"_softmax_backward_data", sig::_softmax_backward_data>::call(
            grad_output, output, dim, input_dtype);
    }
    return softmax_backward(grad_output, output, dim, softmax_backward_api());
}

Tensor log_softmax_backward_kernel(const Tensor& grad_output, const Tensor& output, int64_t dim,
                                   DType input_dtype) {
    if (!native_softmax_backward(grad_output, output, input_dtype) ||
        !log_softmax_backward_api().valid()) {
        return cpu_fallback::Kernel<"_log_softmax_backward_data",
                                    sig::_log_softmax_backward_data>::call(grad_output, output,
                                                                          dim, input_dtype);
    }
    return softmax_backward(grad_output, output, dim, log_softmax_backward_api());
}


// -- global max / min -------------------------------------------------------

Tensor max_kernel(const Tensor& self) {
    const DType out = self.dtype();
    if (!native_reduce_numeric(self, out, max_api())) {
        return cpu_fallback::Kernel<"max", sig::max>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out_t = empty_on({}, out, index);
    if (out_t.numel() == 0) return out_t;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out_t);
    max_api().run(index, xr, outr);
    return out_t;
}

Tensor min_kernel(const Tensor& self) {
    const DType out = self.dtype();
    if (!native_reduce_numeric(self, out, min_api())) {
        return cpu_fallback::Kernel<"min", sig::min>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out_t = empty_on({}, out, index);
    if (out_t.numel() == 0) return out_t;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out_t);
    min_api().run(index, xr, outr);
    return out_t;
}

// -- max_dim / min_dim (return values + indices) ----------------------------

std::tuple<Tensor, Tensor> max_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    const DType out = self.dtype();
    if (!native_reduce_numeric(self, out, max_dim_api())) {
        return cpu_fallback::Kernel<"max.dim", sig::max__dim>::call(self, dim, keepdim);
    }
    const int index = index_of(self.device());
    const int64_t nd = self.dim();
    const int64_t axis = dim < 0 ? dim + nd : dim;
    TP_CHECK(axis >= 0 && axis < nd, "max: dimension ", dim, " out of range for rank ", nd);
    std::vector<int64_t> keep_shape = self.sizes().vec();
    keep_shape[static_cast<size_t>(axis)] = 1;
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (i != axis) final_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
    }
    // CANN aclnnMaxDim supports Float/Half/BFloat16/Int64/Bool; widen narrower ints to Int64.
    const bool widen_int =
        isIntegralType(out, /*includeBool=*/false) && out != DType::Int64;
    const DType calc_dtype = widen_int ? DType::Int64 : out;
    const Tensor src = widen_int ? cast_on_device(self, DType::Int64) : self;
    Tensor vals = empty_on(keep_shape, calc_dtype, index);
    Tensor idx = empty_on(keep_shape, DType::Int64, index);
    if (vals.numel() == 0) {
        return {widen_int ? empty_on(keepdim ? keep_shape : final_shape, out, index)
                          : (keepdim ? vals : vals.view(final_shape)),
                keepdim ? idx : idx.view(final_shape)};
    }
    AclArgs args;
    const AclTensorRef xr = args.tensor(src);
    const AclTensorRef vr = args.tensor(vals);
    const AclTensorRef ir = args.tensor(idx);
    max_dim_api().run(index, xr, axis, true, vr, ir);
    Tensor out_vals = widen_int ? cast_on_device(vals, out) : vals;
    return {keepdim ? out_vals : out_vals.view(final_shape),
            keepdim ? idx : idx.view(final_shape)};
}

std::tuple<Tensor, Tensor> min_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    const DType out = self.dtype();
    if (!native_reduce_numeric(self, out, min_dim_api())) {
        return cpu_fallback::Kernel<"min.dim", sig::min__dim>::call(self, dim, keepdim);
    }
    const int index = index_of(self.device());
    const int64_t nd = self.dim();
    const int64_t axis = dim < 0 ? dim + nd : dim;
    TP_CHECK(axis >= 0 && axis < nd, "min: dimension ", dim, " out of range for rank ", nd);
    std::vector<int64_t> keep_shape = self.sizes().vec();
    keep_shape[static_cast<size_t>(axis)] = 1;
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (i != axis) final_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
    }
    // CANN aclnnMinDim supports Float/Half/BFloat16/Int64/Bool; widen narrower ints to Int64.
    const bool widen_int =
        isIntegralType(out, /*includeBool=*/false) && out != DType::Int64;
    const DType calc_dtype = widen_int ? DType::Int64 : out;
    const Tensor src = widen_int ? cast_on_device(self, DType::Int64) : self;
    Tensor vals = empty_on(keep_shape, calc_dtype, index);
    Tensor idx = empty_on(keep_shape, DType::Int64, index);
    if (vals.numel() == 0) {
        return {widen_int ? empty_on(keepdim ? keep_shape : final_shape, out, index)
                          : (keepdim ? vals : vals.view(final_shape)),
                keepdim ? idx : idx.view(final_shape)};
    }
    AclArgs args;
    const AclTensorRef xr = args.tensor(src);
    const AclTensorRef vr = args.tensor(vals);
    const AclTensorRef ir = args.tensor(idx);
    min_dim_api().run(index, xr, axis, true, vr, ir);
    Tensor out_vals = widen_int ? cast_on_device(vals, out) : vals;
    return {keepdim ? out_vals : out_vals.view(final_shape),
            keepdim ? idx : idx.view(final_shape)};
}

// -- prod -------------------------------------------------------------------

Tensor prod_kernel(const Tensor& self, DType dtype) {
    const DType out = reduce_out_dtype(self, dtype);
    if (!native_reduce_numeric(self, out, prod_api()) || out == DType::Bool) {
        return cpu_fallback::Kernel<"prod", sig::prod>::call(self, dtype);
    }
    const int index = index_of(self.device());
    Tensor result = empty_on({}, out, index);
    if (result.numel() == 0) return result;
    const Tensor src =
        (self.dtype() == DType::Bool ||
         (isIntegralType(self.dtype(), false) && self.dtype() != out))
            ? cast_on_device(self, out)
            : self;
    aclDataType acl_out = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(out, &acl_out), "prod: no device element type for the result");
    AclArgs args;
    const AclTensorRef xr = args.tensor(src);
    const AclTensorRef outr = args.tensor(result);
    prod_api().run(index, xr, acl_out, outr);
    return result;
}

Tensor prod_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
                       DType dtype) {
    const DType out = reduce_out_dtype(self, dtype);
    if (!native_reduce_numeric(self, out, prod_dim_api()) || out == DType::Bool) {
        return cpu_fallback::Kernel<"prod.dim_IntList", sig::prod__dim_IntList>::call(self, dim,
                                                                                       keepdim, dtype);
    }
    const int index = index_of(self.device());
    const int64_t nd = self.dim();
    if (nd == 0) {
        Tensor result = self.dtype() == out ? empty_on({}, out, index) : cast_on_device(self, out);
        if (self.dtype() == out && result.numel() > 0) strided_copy(result, self);
        return keepdim ? result.view({1}) : result;
    }
    std::vector<bool> reduced_axis(static_cast<size_t>(nd), false);
    std::vector<int64_t> axes;
    for (int64_t d : dim) {
        if (d < 0) d += nd;
        TP_CHECK(d >= 0 && d < nd, "prod: dimension ", d, " out of range for rank ", nd);
        reduced_axis[static_cast<size_t>(d)] = true;
        axes.push_back(d);
    }
    if (axes.empty()) {
        axes.resize(static_cast<size_t>(nd));
        for (int64_t i = 0; i < nd; ++i) axes[static_cast<size_t>(i)] = i;
    }
    std::vector<int64_t> keep_shape = self.sizes().vec();
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (reduced_axis[static_cast<size_t>(i)]) {
            keep_shape[static_cast<size_t>(i)] = 1;
            if (keepdim) final_shape.push_back(1);
        } else {
            final_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
        }
    }
    Tensor result = empty_on(keep_shape, out, index);
    const Tensor src =
        (self.dtype() == DType::Bool ||
         (isIntegralType(self.dtype(), false) && self.dtype() != out))
            ? cast_on_device(self, out)
            : self;
    aclDataType acl_out = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(out, &acl_out), "prod: no device element type for the result");
    AclArgs args;
    const AclTensorRef xr = args.tensor(src);
    const AclIntArrayRef dimsr = args.ints(axes);
    const AclTensorRef outr = args.tensor(result);
    prod_dim_api().run(index, xr, axes.empty() ? 0 : axes[0], true, acl_out, outr);
    return keepdim ? result : result.view(final_shape);
}

// -- var / std --------------------------------------------------------------

// Shared body for var and std: ``correction`` is the divisor adjustment
// (1 = unbiased, 0 = biased).  var passes ``unbiased = correction == 1``;
// std passes ``correction`` directly.
Tensor var_std_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction,
                      bool keepdim, bool is_std) {
    const DType out = reduce_out_dtype(self, DType::Undefined);
    if (!native_reduce(self, out, is_std ? std_api() : var_api())) {
        if (is_std) {
            return cpu_fallback::Kernel<"std", sig::std>::call(self, correction);
        }
        return cpu_fallback::Kernel<"var", sig::var>::call(self, correction);
    }
    const int index = index_of(self.device());
    const int64_t nd = self.dim();
    if (nd == 0) {
        Tensor result = empty_on({}, out, index);
        if (result.numel() > 0) strided_copy(result, self);
        return keepdim ? result.view({1}) : result;
    }
    std::vector<bool> reduced_axis(static_cast<size_t>(nd), false);
    std::vector<int64_t> axes;
    for (int64_t d : dim) {
        if (d < 0) d += nd;
        TP_CHECK(d >= 0 && d < nd, "var/std: dimension ", d, " out of range for rank ", nd);
        reduced_axis[static_cast<size_t>(d)] = true;
        axes.push_back(d);
    }
    const bool global = axes.empty();
    if (global) {
        for (int64_t i = 0; i < nd; ++i) reduced_axis[static_cast<size_t>(i)] = true;
    }
    std::vector<int64_t> keep_shape = self.sizes().vec();
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (reduced_axis[static_cast<size_t>(i)]) {
            keep_shape[static_cast<size_t>(i)] = 1;
            if (keepdim) final_shape.push_back(1);
        } else {
            final_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
        }
    }
    Tensor result = empty_on(keep_shape, out, index);
    if (result.numel() == 0) return keepdim ? result : result.view(final_shape);
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclIntArrayRef dimsr = args.ints(axes);
    const AclTensorRef outr = args.tensor(result);
    if (is_std) {
        std_api().run(index, xr, dimsr, correction, true, outr);
    } else {
        var_api().run(index, xr, dimsr, correction == 1, true, outr);
    }
    if (global) {
        Tensor scalar = result.view({});
        return keepdim ? scalar.view(std::vector<int64_t>(nd, 1)) : scalar;
    }
    return keepdim ? result : result.view(final_shape);
}

Tensor var_kernel(const Tensor& self, int64_t correction) {
    return var_std_kernel(self, {}, correction, false, false);
}

Tensor var_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction,
                      bool keepdim) {
    return var_std_kernel(self, dim, correction, keepdim, false);
}

Tensor std_kernel(const Tensor& self, int64_t correction) {
    return var_std_kernel(self, {}, correction, false, true);
}

Tensor std_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction,
                      bool keepdim) {
    return var_std_kernel(self, dim, correction, keepdim, true);
}

// The paired entries answer both moments in one shape.  The toolkit has a
// fused pair operator that writes the deviation and the mean from one pass;
// without it the mean is a reduction of its own.  An empty axis list folds
// every axis.
std::tuple<Tensor, Tensor> moment_pair_kernel(const Tensor& self,
                                              const std::vector<int64_t>& dim, bool unbiased,
                                              bool keepdim, bool is_std) {
    std::vector<int64_t> axes = dim;
    if (axes.empty()) {
        for (int64_t i = 0; i < self.dim(); ++i) axes.push_back(i);
    }
    const OpApi& api = is_std ? std_mean_api() : var_mean_api();
    const DType out = reduce_out_dtype(self, DType::Undefined);
    if (!native_reduce(self, out, api) || self.dim() == 0) {
        const Tensor mean = mean_dim_kernel(self, axes, keepdim, DType::Undefined);
        const Tensor moment = var_std_kernel(self, dim, unbiased ? 1 : 0, keepdim, is_std);
        return {moment, mean};
    }
    const int index = index_of(self.device());
    const int64_t nd = self.dim();
    std::vector<bool> reduced_axis(static_cast<size_t>(nd), false);
    for (int64_t d : dim) {
        if (d < 0) d += nd;
        TP_CHECK(d >= 0 && d < nd, "var_mean/std_mean: dimension ", d, " out of range for rank ",
                 nd);
        reduced_axis[static_cast<size_t>(d)] = true;
    }
    const bool global = dim.empty();
    if (global) {
        for (int64_t i = 0; i < nd; ++i) reduced_axis[static_cast<size_t>(i)] = true;
    }
    std::vector<int64_t> keep_shape = self.sizes().vec();
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (reduced_axis[static_cast<size_t>(i)]) {
            keep_shape[static_cast<size_t>(i)] = 1;
            if (keepdim) final_shape.push_back(1);
        } else {
            final_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
        }
    }
    Tensor moment = empty_on(keep_shape, out, index);
    Tensor mean = empty_on(keep_shape, out, index);
    if (moment.numel() == 0) {
        return {keepdim ? moment : moment.view(final_shape),
                keepdim ? mean : mean.view(final_shape)};
    }
    {
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        const AclIntArrayRef dimsr = args.ints(axes);
        const AclTensorRef mr = args.tensor(moment);
        const AclTensorRef yr = args.tensor(mean);
        api.run(index, xr, dimsr, static_cast<int64_t>(unbiased ? 1 : 0), true, mr, yr);
    }
    if (global) {
        moment = moment.view({});
        mean = mean.view({});
        if (!keepdim) return {moment, mean};
        const std::vector<int64_t> ones(static_cast<size_t>(nd), 1);
        return {moment.view(ones), mean.view(ones)};
    }
    return keepdim ? std::make_tuple(moment, mean)
                   : std::make_tuple(moment.view(final_shape), mean.view(final_shape));
}

std::tuple<Tensor, Tensor> var_mean_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                           bool unbiased, bool keepdim) {
    return moment_pair_kernel(self, dim, unbiased, keepdim, false);
}

std::tuple<Tensor, Tensor> std_mean_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                           bool unbiased, bool keepdim) {
    return moment_pair_kernel(self, dim, unbiased, keepdim, true);
}

// -- amax / amin / aminmax / logsumexp --------------------------------------

// Which axes a reduction folds: an empty ``dim`` folds every axis (the
// global form of these operators).  ``keep_shape`` keeps the folded axes at
// size one for the device operator, ``final_shape`` drops them.
struct ReducePlan {
    std::vector<int64_t> axes;
    std::vector<int64_t> keep_shape;
    std::vector<int64_t> final_shape;
    bool global = false;
};

ReducePlan plan_reduction(const Tensor& self, const std::vector<int64_t>& dim, const char* what) {
    const int64_t nd = self.dim();
    ReducePlan plan;
    std::vector<bool> reduced_axis(static_cast<size_t>(nd), false);
    if (dim.empty()) {
        plan.global = true;
        for (int64_t i = 0; i < nd; ++i) reduced_axis[static_cast<size_t>(i)] = true;
    } else {
        for (int64_t d : dim) {
            if (d < 0) d += nd;
            TP_CHECK(d >= 0 && d < nd, what, ": dimension ", d, " out of range for rank ", nd);
            reduced_axis[static_cast<size_t>(d)] = true;
        }
    }
    plan.keep_shape = self.sizes().vec();
    for (int64_t i = 0; i < nd; ++i) {
        if (reduced_axis[static_cast<size_t>(i)]) {
            plan.axes.push_back(i);
            plan.keep_shape[static_cast<size_t>(i)] = 1;
        } else {
            plan.final_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
        }
    }
    return plan;
}

// The requested view of a result the operator produced keepdim-shaped.
Tensor reduction_result(const Tensor& result, const ReducePlan& plan, bool keepdim) {
    return keepdim ? result : result.view(plan.final_shape);
}

// ``amax`` and ``amin`` share this body: both fold the named axes and keep
// the operand's type.
Tensor minmax_reduce_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
                            const OpApi& api, const char* what) {
    if (self.dim() == 0) {
        const int index = index_of(self.device());
        Tensor scalar = empty_on({}, self.dtype(), index);
        strided_copy(scalar, self);
        return keepdim ? scalar.view({1}) : scalar;
    }
    const ReducePlan plan = plan_reduction(self, dim, what);
    const int index = index_of(self.device());
    Tensor result = empty_on(plan.keep_shape, self.dtype(), index);
    if (result.numel() == 0) return reduction_result(result, plan, keepdim);
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclIntArrayRef dimsr = args.ints(plan.axes);
    const AclTensorRef outr = args.tensor(result);
    api.run(index, xr, dimsr, true, outr);
    return reduction_result(result, plan, keepdim);
}

Tensor amax_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    static const OpApi api("aclnnAmax");
    if (!native_reduce(self, self.dtype(), api)) {
        return cpu_fallback::Kernel<"amax", sig::amax>::call(self, dim, keepdim);
    }
    return minmax_reduce_kernel(self, dim, keepdim, api, "amax");
}

Tensor amin_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    static const OpApi api("aclnnAmin");
    if (!native_reduce(self, self.dtype(), api)) {
        return cpu_fallback::Kernel<"amin", sig::amin>::call(self, dim, keepdim);
    }
    return minmax_reduce_kernel(self, dim, keepdim, api, "amin");
}

std::tuple<Tensor, Tensor> aminmax_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                          bool keepdim) {
    static const OpApi api("aclnnAminmax");
    if (!native_reduce(self, self.dtype(), api) || self.dim() == 0) {
        return cpu_fallback::Kernel<"aminmax", sig::aminmax>::call(self, dim, keepdim);
    }
    const ReducePlan plan = plan_reduction(self, dim, "aminmax");
    const int index = index_of(self.device());
    Tensor low = empty_on(plan.keep_shape, self.dtype(), index);
    Tensor high = empty_on(plan.keep_shape, self.dtype(), index);
    if (low.numel() > 0) {
        AclArgs args;
        const AclTensorRef xr = args.tensor(self);
        const AclIntArrayRef dimsr = args.ints(plan.axes);
        const AclTensorRef lowr = args.tensor(low);
        const AclTensorRef highr = args.tensor(high);
        api.run(index, xr, dimsr, true, lowr, highr);
    }
    return std::make_tuple(reduction_result(low, plan, keepdim),
                           reduction_result(high, plan, keepdim));
}

// The pair over every element, each answer a 0-d value.
// The one-axis spelling of the same pair of extremes.
std::tuple<Tensor, Tensor> aminmax_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    return aminmax_kernel(self, {dim}, keepdim);
}

std::tuple<Tensor, Tensor> aminmax_all_kernel(const Tensor& self) {
    static const OpApi api("aclnnAminmaxAll");
    if (!native_reduce(self, self.dtype(), api) || self.dim() == 0) {
        return cpu_fallback::Kernel<"_aminmax", sig::_aminmax>::call(self);
    }
    const int index = index_of(self.device());
    Tensor low = empty_on({}, self.dtype(), index);
    Tensor high = empty_on({}, self.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef lowr = args.tensor_0d(low);
    const AclTensorRef highr = args.tensor_0d(high);
    api.run(index, xr, lowr, highr);
    return std::make_tuple(low, high);
}

Tensor logsumexp_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    const OpApi& api = logsumexp_api();
    const DType out = isIntegralType(self.dtype(), /*includeBool=*/true) ? DType::Float32
                                                                        : self.dtype();
    if (!native_reduce(self, out, api) || self.dim() == 0) {
        return cpu_fallback::Kernel<"logsumexp", sig::logsumexp>::call(self, dim, keepdim);
    }
    const int index = index_of(self.device());
    const ReducePlan plan = plan_reduction(self, dim, "logsumexp");
    Tensor result = empty_on(keepdim ? plan.keep_shape : plan.final_shape, out, index);
    AclArgs args;
    // The operator library handles the input strides and output reduction shape.
    const AclTensorRef xr = args.tensor(self);
    const AclIntArrayRef dimsr = args.ints(plan.axes);
    const AclTensorRef outr = result.dim() == 0 ? args.tensor_0d(result) : args.tensor(result);
    api.run(index, xr, dimsr, keepdim, outr);
    return result;
}

// -- norm / linalg.vector_norm / dist ---------------------------------------

const OpApi& norm_api() {
    static const OpApi api("aclnnNorm");
    return api;
}

const OpApi& linalg_norm_api() {
    static const OpApi api("aclnnLinalgVectorNorm");
    return api;
}

// ``ord`` over ``dim`` (all when empty).  The two norm spellings take
// different operators: the plain form leaves the accumulation type to the
// operand, while the linalg form names it, so a lower-precision operand can
// produce a wider result.
std::optional<Tensor> norm_on_device(const Tensor& self, const Scalar& ord,
                                     const std::vector<int64_t>& dim, bool keepdim,
                                     DType out_dtype, const OpApi& api, bool naming_type) {
    if (!self.device().is_privateuse1() || !api.valid() || self.dim() == 0 ||
        self.dim() > kMaxAclDims || !is_native_float(self.dtype()) ||
        !is_native_float(out_dtype) || has_negative_stride(self)) {
        return std::nullopt;
    }
    aclDataType acl_out = ACL_DT_UNDEFINED;
    if (!acl_dtype_of(out_dtype, &acl_out)) return std::nullopt;
    const int index = index_of(self.device());
    const ReducePlan plan = plan_reduction(self, dim, "norm");
    Tensor out = empty_on(plan.keep_shape, out_dtype, index);
    if (out.numel() == 0) return reduction_result(out, plan, keepdim);
    AclArgs args;
    const AclTensorRef xr = args.tensor(dense(self));
    const AclIntArrayRef dimsr = args.ints(plan.axes);
    const AclTensorRef outr = args.tensor(out);
    DType ord_dtype = ord.dtype();
    aclDataType ord_probe = ACL_DT_UNDEFINED;
    if (!acl_dtype_of(ord_dtype, &ord_probe)) ord_dtype = DType::Float32;
    const AclScalarRef ordr = args.scalar(ord, ord_dtype);
    if (naming_type) {
        api.run(index, xr, ordr, dimsr, true, acl_out, outr);
    } else {
        api.run(index, xr, ordr, dimsr, true, outr);
    }
    return reduction_result(out, plan, keepdim);
}

Tensor norm_kernel(const Tensor& self, double p) {
    if (auto r = norm_on_device(self, Scalar(p), {}, false, self.dtype(), norm_api(), false)) {
        return *r;
    }
    return cpu_fallback::Kernel<"norm", sig::norm>::call(self, p);
}

Tensor norm_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, double p,
                       bool keepdim) {
    if (auto r = norm_on_device(self, Scalar(p), dim, keepdim, self.dtype(), norm_api(), false)) {
        return *r;
    }
    return cpu_fallback::Kernel<"norm.dim", sig::norm__dim>::call(self, dim, p, keepdim);
}

// The Frobenius spelling is the second-order vector norm over at most two
// axes.
Tensor frobenius_norm_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                 bool keepdim) {
    if (dim.size() > 2) {
        TP_THROW(ValueError, "frobenius_norm: Expected at most 2 dimensions, but got ",
                 dim.size(), " dimensions instead");
    }
    return norm_dim_kernel(self, dim, 2.0, keepdim);
}

// A requested accumulation type wins over the operand's own type.
DType norm_out_dtype(const Tensor& self, DType dtype) {
    return dtype == DType::Undefined ? self.dtype() : dtype;
}

Tensor linalg_vector_norm_kernel(const Tensor& self, const Scalar& ord,
                                 const std::optional<std::vector<int64_t>>& dim, bool keepdim,
                                 std::optional<DType> dtype) {
    const DType out = norm_out_dtype(self, dtype.value_or(DType::Undefined));
    const std::vector<int64_t> dims = dim.value_or(std::vector<int64_t>{});
    if (auto r = norm_on_device(self, ord, dims, keepdim, out, linalg_norm_api(), true)) return *r;
    return cpu_fallback::Kernel<"linalg_vector_norm",
                                sig::linalg_vector_norm>::call(self, ord, dim, keepdim, dtype);
}

// -- native norm -------------------------------------------------------------

// The reduction behind every norm spelling: a full fold unless axes are
// listed.  A zero-dimensional operand holds one value, so its norm is that
// value's magnitude.
std::optional<Tensor> native_norm_on_device(const Tensor& self, const std::optional<Scalar>& p,
                                            const std::vector<int64_t>& dim, bool keepdim,
                                            const std::optional<DType>& dtype) {
    if (!self.device().is_privateuse1() || self.is_sparse() || self.dim() > kMaxAclDims ||
        !is_native_float(self.dtype()) || has_negative_stride(self)) {
        return std::nullopt;
    }
    const DType out = norm_out_dtype(self, dtype.value_or(DType::Undefined));
    if (!is_native_float(out)) return std::nullopt;
    const Scalar ord = p.value_or(Scalar(2.0));
    const Tensor operand = compute_operand(self, out);
    if (self.dim() == 0) {
        if (!dim.empty()) return std::nullopt;
        const Tensor magnitude = operand.abs();
        return magnitude.device().is_privateuse1() ? std::optional<Tensor>(magnitude)
                                                   : std::nullopt;
    }
    return norm_on_device(operand, ord, dim, keepdim, out, norm_api(), false);
}

Tensor native_norm_kernel(const Tensor& self, const Scalar& p) {
    if (auto r = native_norm_on_device(self, std::optional<Scalar>(p), {}, false, std::nullopt)) {
        return *r;
    }
    return cpu_fallback::Kernel<"native_norm", sig::native_norm>::call(self, p);
}

Tensor native_norm_dim_kernel(const Tensor& self, const std::optional<Scalar>& p,
                              const std::vector<int64_t>& dim, bool keepdim,
                              std::optional<DType> dtype) {
    if (auto r = native_norm_on_device(self, p, dim, keepdim, dtype)) return *r;
    return cpu_fallback::Kernel<"native_norm.ScalarOpt_dim_dtype",
                                sig::native_norm__ScalarOpt_dim_dtype>::call(self, p, dim,
                                                                             keepdim, dtype);
}

// The general norm entry: an order over one axis, or the default order over
// every axis, is the vector norm; a matrix order over two axes needs the
// singular values and stays on the host.
Tensor linalg_norm_kernel(const Tensor& self, const std::optional<Scalar>& ord,
                          const std::optional<std::vector<int64_t>>& dim, bool keepdim,
                          std::optional<DType> dtype) {
    const DType out = norm_out_dtype(self, dtype.value_or(DType::Undefined));
    const bool matrix_order =
        ord.has_value() &&
        ((dim.has_value() && dim->size() == 2) || (!dim.has_value() && self.dim() == 2));
    const bool vector_shape =
        !matrix_order &&
        (dim.has_value() ? dim->size() == 1 : self.dim() == 1);
    const bool plain = !ord.has_value() && !matrix_order;
    if (vector_shape || plain) {
        const std::vector<int64_t> dims = dim.value_or(std::vector<int64_t>{});
        const Scalar exponent = ord.value_or(Scalar(2));
        if (auto r = norm_on_device(self, exponent, dims, keepdim, out, linalg_norm_api(), true)) {
            return *r;
        }
    }
    return cpu_fallback::Kernel<"linalg_norm", sig::linalg_norm>::call(self, ord, dim, keepdim,
                                                                       dtype);
}

Tensor linalg_norm_ord_str_kernel(const Tensor& self, const std::string& ord,
                                  const std::optional<std::vector<int64_t>>& dim, bool keepdim,
                                  std::optional<DType> dtype) {
    const bool fro =
        ord == "fro" && (dim.has_value() ? dim->size() == 2 : self.dim() == 2);
    if (fro) {
        const DType out = norm_out_dtype(self, dtype.value_or(DType::Undefined));
        const std::vector<int64_t> dims =
            dim.value_or(std::vector<int64_t>{0, 1});
        if (auto r = norm_on_device(self, Scalar(2), dims, keepdim, out, linalg_norm_api(), true)) {
            return *r;
        }
    }
    return cpu_fallback::Kernel<"linalg_norm.ord_str", sig::linalg_norm__ord_str>::call(
        self, ord, dim, keepdim, dtype);
}

// The `powsum` reduction: pow(abs(self), ord) summed over the named dims,
// keeping them as size one when requested.
Tensor linalg__powsum_kernel(const Tensor& self, const Scalar& ord,
                             const std::optional<std::vector<int64_t>>& dim,
                             bool keepdim, std::optional<DType> dtype) {
    if (ord.isComplex()) {
        TP_THROW(TypeError, "linalg power sum order must be real");
    }
    const DType out = dtype.value_or(self.dtype());
    const bool native = self.device().is_privateuse1() &&
                        self.dim() <= kMaxAclDims &&
                        is_native_float(self.dtype()) &&
                        !has_negative_stride(self);
    if (!native) {
        return cpu_fallback::Kernel<"linalg__powsum", sig::linalg__powsum>::call(
            self, ord, dim, keepdim, dtype);
    }
    Tensor powers = self.abs().pow(ord);
    if (!is_native_float(powers.dtype())) {
        return cpu_fallback::Kernel<"linalg__powsum", sig::linalg__powsum>::call(
            self, ord, dim, keepdim, dtype);
    }
    Tensor result;
    if (!dim.has_value() || dim->empty()) {
        if (keepdim) {
            std::vector<int64_t> all(dim.value_or(std::vector<int64_t>{}));
            all.clear();
            for (int64_t d = 0; d < self.dim(); ++d) all.push_back(d);
            result = powers.sum(all, true, out);
        } else {
            result = powers.sum(out);
        }
    } else {
        result = powers.sum(*dim, keepdim, out);
    }
    if (result.dtype() != out) result = result.to(out);
    return result;
}

// ``self - other`` over the broadcast shape, the operand ``dist`` reduces.
std::optional<Tensor> broadcast_sub(const Tensor& a, const Tensor& b) {
    static const OpApi api("aclnnSub");
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1() ||
        a.dtype() != b.dtype() || !is_native_float(a.dtype()) || !api.valid()) {
        return std::nullopt;
    }
    if (a.dim() > kMaxAclDims || b.dim() > kMaxAclDims || has_negative_stride(a) ||
        has_negative_stride(b)) {
        return std::nullopt;
    }
    const std::vector<int64_t> shape = broadcast_shapes(a.sizes(), b.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) return std::nullopt;
    const int index = index_of(a.device());
    Tensor out = empty_on(shape, a.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ar = args.tensor(dense(a));
    const AclTensorRef br = args.tensor(dense(b));
    const AclTensorRef outr = args.tensor(out);
    api.run(index, ar, br, args.scalar(Scalar(1), a.dtype()), outr);
    return out;
}

Tensor dist_kernel(const Tensor& self, const Tensor& other, const Scalar& p) {
    if (auto diff = broadcast_sub(self, other)) {
        if (auto r = norm_on_device(*diff, p, {}, false, diff->dtype(), norm_api(), false)) {
            return *r;
        }
    }
    return cpu_fallback::Kernel<"dist", sig::dist>::call(self, other, p);
}

// -- pairwise distance -------------------------------------------------------

// The distance of every unordered pair of rows of a two-dimensional operand,
// in row-major pair order.
Tensor pdist_kernel(const Tensor& self, double p) {
    static const OpApi api("aclnnPdist");
    const bool native = self.device().is_privateuse1() && is_native_float(self.dtype()) &&
                        self.dim() == 2 && !has_negative_stride(self) && api.valid();
    const int64_t rows = self.dim() == 2 ? self.sizes()[0] : 0;
    if (!native || rows <= 1 || self.sizes()[1] == 0 || p < 0 ||
        (!std::isinf(p) && p > std::numeric_limits<float>::max())) {
        return cpu_fallback::Kernel<"pdist", sig::pdist>::call(self, p);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({rows * (rows - 1) / 2}, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    const float exponent =
        std::isinf(p) ? std::numeric_limits<float>::infinity() : static_cast<float>(p);
    api.run(index, xr, exponent, outr);
    return out;
}

// -- pairwise distance -------------------------------------------------------

// The distance over the trailing axis after the operands are offset by eps.
Tensor pairwise_distance_kernel(const Tensor& x1, const Tensor& x2, double p, double eps,
                                bool keepdim) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"pairwise_distance", sig::pairwise_distance>::call(
            x1, x2, p, eps, keepdim);
    };
    if (!x1.device().is_privateuse1() || !x2.device().is_privateuse1()) return host();
    std::optional<Tensor> shifted = broadcast_sub(x1, x2);
    if (!shifted) return host();
    Tensor diff = shifted->add(Scalar(eps));
    if (diff.dim() == 0 || !diff.device().is_privateuse1()) return host();
    const std::vector<int64_t> dim{diff.dim() - 1};
    if (auto r = norm_on_device(diff, Scalar(p), dim, keepdim, diff.dtype(), norm_api(), false)) {
        return *r;
    }
    return host();
}

// -- fused error reductions --------------------------------------------------

// The accumulation type of a two-operand error reduction: a floating operand
// carries the result, narrow floats widen to single precision, and integers
// widen to 64 bits.
DType error_reduce_dtype(const Tensor& a, const Tensor& b) {
    const bool a_float = isFloatingType(a.dtype());
    const bool b_float = isFloatingType(b.dtype());
    DType out = (a_float || b_float)
                    ? (a_float ? a.dtype() : b.dtype())
                    : (isIntegralType(a.dtype(), true) ? DType::Int64 : a.dtype());
    if (out == DType::Float16 || out == DType::BFloat16) out = DType::Float32;
    return out;
}

// sum((a - b)^2) or sum(|a - b|) over the named axes, computed in one lane and
// then reduced.
std::optional<Tensor> dual_error(const Tensor& self, const Tensor& other,
                                 const std::vector<int64_t>& dims, bool keepdim,
                                 bool squared) {
    const DType out = error_reduce_dtype(self, other);
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        !is_native_float(out) || self.dim() == 0 || self.dim() != other.dim() ||
        self.sizes().vec() != other.sizes().vec() || self.numel() == 0 ||
        self.dim() > kMaxAclDims || has_negative_stride(self) ||
        has_negative_stride(other)) {
        return std::nullopt;
    }
    for (int64_t d : dims) {
        const int64_t axis = d < 0 ? d + self.dim() : d;
        if (axis < 0 || axis >= self.dim()) return std::nullopt;
    }
    const Tensor a = compute_operand(self, out);
    const Tensor b = compute_operand(other, out);
    const Tensor diff = a.sub(b);
    const Tensor value = squared ? diff.mul(diff) : diff.abs();
    Tensor result = value.sum(dims, keepdim);
    if (!result.device().is_privateuse1()) return std::nullopt;
    return result;
}

Tensor sum_squared_error_kernel(const Tensor& self, const Tensor& other,
                                const std::vector<int64_t>& dims, bool keepdim) {
    if (auto r = dual_error(self, other, dims, keepdim, true)) return *r;
    return cpu_fallback::Kernel<"sum_squared_error", sig::sum_squared_error>::call(
        self, other, dims, keepdim);
}

Tensor sum_abs_error_kernel(const Tensor& self, const Tensor& other,
                            const std::vector<int64_t>& dims, bool keepdim) {
    if (auto r = dual_error(self, other, dims, keepdim, false)) return *r;
    return cpu_fallback::Kernel<"sum_abs_error", sig::sum_abs_error>::call(
        self, other, dims, keepdim);
}

// -- mean/sum backward -------------------------------------------------------

bool native_gradient_operand(const Tensor& t) {
    return t.device().is_privateuse1() && is_native_float(t.dtype()) &&
           t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

// Deeper ranks may name the reduced axes from the end; the restored order is
// ascending, because the surviving axes stay left-packed in the forward
// answer.
std::vector<int64_t> normalize_reduce_dims(const std::vector<int64_t>& dims, int64_t ndim,
                                           bool check_duplicates, const char* name) {
    std::vector<int64_t> normalized;
    normalized.reserve(dims.size());
    for (int64_t d : dims) {
        if (d < 0) d += ndim;
        if (d < 0 || d >= ndim) {
            TP_THROW(IndexError, name, ": dimension out of range");
        }
        normalized.push_back(d);
    }
    std::sort(normalized.begin(), normalized.end());
    if (check_duplicates &&
        std::adjacent_find(normalized.begin(), normalized.end()) != normalized.end()) {
        TP_THROW(RuntimeError, name, ": duplicate dimensions");
    }
    return normalized;
}

// The adjoint of a mean restores the reduced axes as unit dims, stretches them
// back to the input shape and divides by how many elements the fold averaged.
Tensor mean_dim_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const std::vector<int64_t>& dim, bool keepdim) {
    auto host = [&] {
        return cpu_fallback::Kernel<"mean_dim_backward", sig::mean_dim_backward>::call(
            grad_output, self, dim, keepdim);
    };
    if (!native_gradient_operand(grad_output) || !native_gradient_operand(self)) {
        return host();
    }
    const std::vector<int64_t> normalized =
        normalize_reduce_dims(dim, self.dim(), true, "mean.dim backward");
    Tensor expanded = grad_output;
    if (!keepdim) {
        for (int64_t d : normalized) expanded = expanded.unsqueeze(d);
    }
    int64_t count = 1;
    for (int64_t d : normalized) count *= self.size(d);
    Tensor grad = expanded.expand(self.sizes().vec()).div(
        Scalar(static_cast<float>(count)));
    if (grad.dtype() != self.dtype()) grad = cast_on_device(grad, self.dtype());
    return grad.device().is_privateuse1() ? grad : host();
}

// The adjoint of a sum restores the reduced axes as unit dims and stretches
// them back; every element of a reduced axis receives the whole gradient.
Tensor sum_dim_backward_kernel(const Tensor& grad_output, const Tensor& self,
                               const std::vector<int64_t>& dim, bool keepdim) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_sum_dim_backward", sig::_sum_dim_backward>::call(
            grad_output, self, dim, keepdim);
    };
    if (!native_gradient_operand(grad_output) || !native_gradient_operand(self)) {
        return host();
    }
    const std::vector<int64_t> normalized =
        normalize_reduce_dims(dim, self.dim(), false, "sum.dim backward");
    Tensor expanded = grad_output;
    if (!keepdim) {
        for (int64_t d : normalized) expanded = expanded.unsqueeze(d);
    }
    Tensor grad = expanded.expand(self.sizes().vec());
    return grad.device().is_privateuse1() ? grad : host();
}
} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUReduceKernels) {
    m.impl("sum", static_cast<sig::sum*>(&sum_kernel));
    m.impl("sum.dim_IntList", static_cast<sig::sum__dim_IntList*>(&sum_dim_kernel));
    m.impl("mean_dim_backward",
           static_cast<sig::mean_dim_backward*>(&mean_dim_backward_kernel));
    m.impl("_sum_dim_backward",
           static_cast<sig::_sum_dim_backward*>(&sum_dim_backward_kernel));
    m.impl("mean", static_cast<sig::mean*>(&mean_kernel));
    m.impl("mean.dim", static_cast<sig::mean__dim*>(&mean_dim_kernel));
    m.impl("nansum", static_cast<sig::nansum*>(&nansum_kernel));
    m.impl("nanmean", static_cast<sig::nanmean*>(&nanmean_kernel));
    m.impl("softmax", static_cast<sig::softmax*>(&softmax_dtype_kernel));
    m.impl("log_softmax", static_cast<sig::log_softmax*>(&log_softmax_dtype_kernel));
    m.impl("_softmax", static_cast<sig::_softmax*>(&softmax_kernel));
    m.impl("_log_softmax", static_cast<sig::_log_softmax*>(&log_softmax_kernel));
    m.impl("_softmax_backward_data",
           static_cast<sig::_softmax_backward_data*>(&softmax_backward_kernel));
    m.impl("_log_softmax_backward_data",
           static_cast<sig::_log_softmax_backward_data*>(&log_softmax_backward_kernel));
    m.impl("max", static_cast<sig::max*>(&max_kernel));
    m.impl("min", static_cast<sig::min*>(&min_kernel));
    m.impl("max.dim", static_cast<sig::max__dim*>(&max_dim_kernel));
    m.impl("min.dim", static_cast<sig::min__dim*>(&min_dim_kernel));
    m.impl("prod", static_cast<sig::prod*>(&prod_kernel));
    m.impl("prod.dim_IntList", static_cast<sig::prod__dim_IntList*>(&prod_dim_kernel));
    m.impl("var", static_cast<sig::var*>(&var_kernel));
    m.impl("var.dim", static_cast<sig::var__dim*>(&var_dim_kernel));
    m.impl("std", static_cast<sig::std*>(&std_kernel));
    m.impl("std.dim", static_cast<sig::std__dim*>(&std_dim_kernel));
    m.impl("var_mean", static_cast<sig::var_mean*>(&var_mean_kernel));
    m.impl("std_mean", static_cast<sig::std_mean*>(&std_mean_kernel));
    m.impl("amax", static_cast<sig::amax*>(&amax_kernel));
    m.impl("amin", static_cast<sig::amin*>(&amin_kernel));
    m.impl("aminmax", static_cast<sig::aminmax*>(&aminmax_kernel));
    m.impl("_aminmax", static_cast<sig::_aminmax*>(&aminmax_all_kernel));
    m.impl("_aminmax.dim", static_cast<sig::_aminmax__dim*>(&aminmax_dim_kernel));
    m.impl("logsumexp", static_cast<sig::logsumexp*>(&logsumexp_kernel));
    m.impl("norm", static_cast<sig::norm*>(&norm_kernel));
    m.impl("norm.dim", static_cast<sig::norm__dim*>(&norm_dim_kernel));
    m.impl("native_norm", static_cast<sig::native_norm*>(&native_norm_kernel));
    m.impl("native_norm.ScalarOpt_dim_dtype",
           static_cast<sig::native_norm__ScalarOpt_dim_dtype*>(&native_norm_dim_kernel));
    m.impl("frobenius_norm.dim",
           static_cast<sig::frobenius_norm__dim*>(&frobenius_norm_dim_kernel));
    m.impl("linalg_vector_norm",
           static_cast<sig::linalg_vector_norm*>(&linalg_vector_norm_kernel));
    m.impl("dist", static_cast<sig::dist*>(&dist_kernel));
    m.impl("linalg_norm", static_cast<sig::linalg_norm*>(&linalg_norm_kernel));
    m.impl("linalg_norm.ord_str",
           static_cast<sig::linalg_norm__ord_str*>(&linalg_norm_ord_str_kernel));
    m.impl("linalg__powsum", static_cast<sig::linalg__powsum*>(&linalg__powsum_kernel));
    m.impl("pdist", static_cast<sig::pdist*>(&pdist_kernel));
    m.impl("pairwise_distance", static_cast<sig::pairwise_distance*>(&pairwise_distance_kernel));
    m.impl("sum_squared_error",
           static_cast<sig::sum_squared_error*>(&sum_squared_error_kernel));
    m.impl("sum_abs_error", static_cast<sig::sum_abs_error*>(&sum_abs_error_kernel));
}

} // namespace npu
} // namespace tensorplay
