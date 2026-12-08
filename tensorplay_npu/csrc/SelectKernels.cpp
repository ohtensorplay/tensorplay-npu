// Selection and counting operators: masked_select, nonzero, one_hot,
// bincount, count_nonzero and unique.  Most of these decide their output
// extent on the device while they run, so they follow the same shape as the
// reference implementation: allocate the largest extent the operator can
// produce, launch, wait for it, then read the real extent back from the
// output descriptor.

#include <algorithm>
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

bool on_device(const Tensor& t) { return t.device().is_privateuse1(); }

Tensor dense(const Tensor& t) { return t.is_contiguous() ? t : contiguous_on_device(t); }

std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    int64_t acc = 1;
    for (size_t i = shape.size(); i-- > 0;) {
        strides[i] = acc;
        acc *= shape[i];
    }
    return strides;
}

// A tensor over the first ``real.size()`` elements of ``buf``'s storage,
// shaped the way the operator reported.  ``buf`` keeps its larger allocation
// so nothing is copied.
Tensor reshaped(const Tensor& buf, const std::vector<int64_t>& real) {
    return buf.as_strided(real, contiguous_strides(real));
}

// A one-element device tensor filled with ``value``; the operators that take
// on/off values read them as ordinary tensors.
Tensor constant_on(const std::vector<int64_t>& shape, DType dtype, int index,
                   const Scalar& value) {
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    static const OpApi fill("aclnnInplaceFillScalar");
    TP_CHECK(fill.valid(), "aclnnInplaceFillScalar is missing from the operator library");
    AclArgs args;
    const AclTensorRef self = args.tensor(out);
    fill.run(index, self, args.scalar(value, dtype));
    return out;
}

// The largest (or smallest) element of ``x`` read back on the host.  The
// reduction stays on the device even for integer inputs, which the generic
// reduce path would otherwise stage through the host.
int64_t extreme_scalar(const Tensor& x, bool want_max, int index) {
    static const OpApi max_api("aclnnMax");
    static const OpApi min_api("aclnnMin");
    const OpApi& api = want_max ? max_api : min_api;
    if (!api.valid() || x.dim() > kMaxAclDims || has_negative_stride(x)) {
        return want_max ? x.max().item().to<int64_t>() : x.min().item().to<int64_t>();
    }
    // The reduction writes a single value, which the descriptor exposes as a
    // one-element tensor.
    Tensor out = empty_on({}, x.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return out.item().to<int64_t>();
}

// -- masked_select ----------------------------------------------------------

Tensor masked_select_kernel(const Tensor& self, const Tensor& mask) {
    static const OpApi api("aclnnMaskedSelect");
    if (!on_device(self) || !on_device(mask) || !api.valid() || mask.dtype() != DType::Bool ||
        self.dim() > kMaxAclDims || mask.dim() > kMaxAclDims) {
        return cpu_fallback::Kernel<"masked_select", sig::masked_select>::call(self, mask);
    }
    const int index = index_of(self.device());
    // Both operands broadcast against each other before the selection.
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), mask.sizes());
    // The operator works on ranked operands; a scalar pair is left to the
    // generic path.
    if (shape.empty()) {
        return cpu_fallback::Kernel<"masked_select", sig::masked_select>::call(self, mask);
    }
    const Tensor x = dense(shape == self.sizes().vec() ? self : self.expand(shape));
    const Tensor m = dense(shape == mask.sizes().vec() ? mask : mask.expand(shape));
    int64_t total = 1;
    for (int64_t d : shape) total *= d;
    if (total == 0) return empty_on({0}, self.dtype(), index);
    Tensor out = empty_on({total}, self.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef mr = args.tensor(m);
    const AclTensorRef outr = args.tensor(out);
    api.run_dynamic(index, xr, mr, outr);
    return reshaped(out, view_shape_of(outr.ptr));
}

// -- nonzero ----------------------------------------------------------------

Tensor nonzero_kernel(const Tensor& self) {
    static const OpApi api("aclnnNonzero");
    if (!on_device(self) || !api.valid() || self.dim() == 0 || self.dim() > kMaxAclDims) {
        return cpu_fallback::Kernel<"nonzero", sig::nonzero>::call(self);
    }
    const int index = index_of(self.device());
    const int64_t dim = self.dim();
    const Tensor x = dense(self);
    const int64_t total = x.numel();
    if (total == 0) return empty_on({0, dim}, DType::Int64, index);
    // The operator may report up to one row per element.
    Tensor out = empty_on({total, dim}, DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run_dynamic(index, xr, outr);
    return reshaped(out, view_shape_of(outr.ptr));
}

// -- one_hot ----------------------------------------------------------------

Tensor one_hot_kernel(const Tensor& self, int64_t num_classes) {
    static const OpApi api("aclnnOneHot");
    if (!on_device(self) || !api.valid() || self.dtype() != DType::Int64 ||
        self.dim() > kMaxAclDims) {
        return cpu_fallback::Kernel<"one_hot", sig::one_hot>::call(self, num_classes);
    }
    // An empty input cannot infer a depth and the reference implementation
    // rejects the case outright, so leave the reporting to it.
    if (self.numel() == 0) {
        return cpu_fallback::Kernel<"one_hot", sig::one_hot>::call(self, num_classes);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const int64_t lowest = extreme_scalar(x, /*want_max=*/false, index);
    TP_CHECK(lowest >= 0, "Class values must be non-negative.");
    const int64_t highest = extreme_scalar(x, /*want_max=*/true, index);
    int64_t depth = num_classes;
    if (depth == -1) {
        depth = highest + 1;
    } else {
        TP_CHECK(depth > highest, "Class values must be smaller than num_classes.");
    }
    std::vector<int64_t> out_shape = x.sizes().vec();
    out_shape.push_back(depth);
    Tensor out = empty_on(out_shape, DType::Int64, index);
    if (out.numel() == 0) return out;
    // The two labels are fixed: one inside the class, zero elsewhere.
    Tensor on = constant_on({1}, DType::Int64, index, Scalar(int64_t(1)));
    Tensor off = constant_on({1}, DType::Int64, index, Scalar(int64_t(0)));
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef onr = args.tensor(on);
    const AclTensorRef offr = args.tensor(off);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, static_cast<int32_t>(depth), onr, offr, int64_t(-1), outr);
    return out;
}

// -- bincount ---------------------------------------------------------------

bool bincount_input_dtype(DType dtype) {
    return dtype == DType::Int8 || dtype == DType::Int16 || dtype == DType::Int32 ||
           dtype == DType::Int64 || dtype == DType::UInt8;
}

bool bincount_weight_dtype(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float16 || dtype == DType::Float64 ||
           dtype == DType::Int8 || dtype == DType::Int16 || dtype == DType::Int32 ||
           dtype == DType::Int64 || dtype == DType::UInt8 || dtype == DType::Bool;
}

Tensor bincount_kernel(const Tensor& self, const std::optional<Tensor>& weights,
                       int64_t minlength) {
    static const OpApi api("aclnnBincount");
    const bool weights_ok =
        !weights.has_value() ||
        (on_device(*weights) && weights->dim() == 1 &&
         weights->numel() == self.numel() &&
         bincount_weight_dtype(weights->dtype()));
    if (!on_device(self) || !api.valid() || self.dim() != 1 || self.numel() == 0 ||
        !bincount_input_dtype(self.dtype()) || !weights_ok) {
        return cpu_fallback::Kernel<"bincount", sig::bincount>::call(self, weights, minlength);
    }
    TP_CHECK(minlength >= 0, "minlength should be >= 0");
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const int64_t lowest = extreme_scalar(x, /*want_max=*/false, index);
    TP_CHECK(lowest >= 0, "bincount only supports 1-d non-negative integral inputs.");
    const int64_t highest = extreme_scalar(x, /*want_max=*/true, index);
    TP_CHECK(highest < std::numeric_limits<int64_t>::max(), "maximum value of input overflowed");
    const int64_t length = std::max<int64_t>(highest + 1, minlength);

    // The result matches the reference implementation: int64 without weights,
    // float32 for float32 weights and float64 for every other weight type.
    DType out_dtype = DType::Int64;
    Tensor w;
    if (weights.has_value()) {
        w = dense(*weights);
        out_dtype = w.dtype() == DType::Float32 ? DType::Float32 : DType::Float64;
    }
    Tensor out = empty_on({length}, out_dtype, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclMaybeTensorRef wr =
        args.maybe_tensor(weights.has_value() ? std::optional<Tensor>(w) : std::nullopt);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, wr, minlength, outr);
    return out;
}

// A sorted index vector becomes the row-pointer vector of a compressed
// layout: per-row counts and their running total behind a leading zero.
Tensor coo_to_csr_kernel(const Tensor& self, int64_t size, bool out_int32) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"_convert_indices_from_coo_to_csr",
                                    sig::_convert_indices_from_coo_to_csr>::call(self, size,
                                                                                 out_int32);
    };
    if (!on_device(self) || self.dim() > 1 || size < 0 ||
        !bincount_input_dtype(self.dtype()) || has_negative_stride(self)) {
        return host();
    }
    const DType out_dtype = out_int32 ? DType::Int32 : DType::Int64;
    if (self.numel() == 0) {
        return Tensor::zeros({size + 1}, out_dtype, self.device());
    }
    const Tensor counts = bincount_kernel(self, std::nullopt, size);
    if (!counts.device().is_privateuse1()) return host();
    const Tensor leading = Tensor::zeros({1}, counts.dtype(), self.device());
    const Tensor prefix = Tensor::cat({leading, counts.cumsum(0)}, 0);
    const Tensor out = prefix.narrow(0, 0, size + 1);
    if (!out.device().is_privateuse1()) return host();
    return out.dtype() == out_dtype ? out : cast_on_device(out, out_dtype);
}

// -- count_nonzero ----------------------------------------------------------

bool count_nonzero_dtype(DType dtype) {
    switch (dtype) {
        case DType::Float32:
        case DType::Float16:
        case DType::BFloat16:
        case DType::Float64:
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
        case DType::UInt8:
        case DType::Bool:
            return true;
        default:
            return false;
    }
}

Tensor count_nonzero_kernel(const Tensor& self, const std::vector<int64_t>& dim) {
    static const OpApi ne_api("aclnnNeScalar");
    static const OpApi sum_api("aclnnReduceSum");
    if (!on_device(self) || !ne_api.valid() || !sum_api.valid() || self.dim() == 0 ||
        self.dim() > kMaxAclDims || self.numel() == 0 ||
        !count_nonzero_dtype(self.dtype())) {
        return cpu_fallback::Kernel<"count_nonzero", sig::count_nonzero>::call(self, dim);
    }
    const int index = index_of(self.device());
    const int64_t nd = self.dim();
    const Tensor x = dense(self);
    // A boolean mask summed as int64 gives the exact count on the device.
    Tensor mask = empty_on(x.sizes().vec(), DType::Bool, index);
    {
        AclArgs args;
        const AclTensorRef xr = args.tensor(x);
        const AclScalarRef zero = args.scalar(Scalar(int64_t(0)), x.dtype());
        const AclTensorRef mr = args.tensor(mask);
        ne_api.run(index, xr, zero, mr);
    }
    std::vector<bool> reduced(static_cast<size_t>(nd), dim.empty());
    for (int64_t d : dim) {
        if (d < 0) d += nd;
        TP_CHECK(d >= 0 && d < nd, "count_nonzero: dimension ", d, " out of range for rank ", nd);
        reduced[static_cast<size_t>(d)] = true;
    }
    std::vector<int64_t> axes;
    std::vector<int64_t> keep_shape;
    std::vector<int64_t> final_shape;
    for (int64_t i = 0; i < nd; ++i) {
        if (reduced[static_cast<size_t>(i)]) {
            axes.push_back(i);
            keep_shape.push_back(1);
        } else {
            keep_shape.push_back(x.size(i));
            final_shape.push_back(x.size(i));
        }
    }
    Tensor out = empty_on(keep_shape, DType::Int64, index);
    {
        AclArgs args;
        const AclTensorRef mr = args.tensor(mask);
        const AclIntArrayRef dr = args.ints(axes);
        const AclTensorRef outr = args.tensor(out);
        sum_api.run(index, mr, dr, true, ACL_INT64, outr);
    }
    return out.view(final_shape);
}

// -- median / nanmedian -----------------------------------------------------

// The global median is the middle value of the flattened operand, a scalar.
Tensor median_kernel(const Tensor& self) {
    static const OpApi api("aclnnMedian");
    const bool native = on_device(self) && is_native_float(self.dtype()) && api.valid() &&
                        self.dim() <= kMaxAclDims && !has_negative_stride(self) &&
                        self.numel() > 0;
    if (!native) {
        return cpu_fallback::Kernel<"median", sig::median>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({}, self.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(dense(self));
    const AclTensorRef outr = args.tensor_0d(out);
    api.run(index, xr, outr);
    return out;
}

std::optional<std::tuple<Tensor, Tensor>> median_dim_on_device(const Tensor& self, int64_t dim,
                                                               bool keepdim, const OpApi& api) {
    if (!on_device(self) || !is_native_float(self.dtype()) || !api.valid() ||
        self.dim() == 0 || self.dim() > kMaxAclDims || has_negative_stride(self) ||
        self.numel() == 0) {
        return std::nullopt;
    }
    int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) return std::nullopt;
    std::vector<int64_t> shape = self.sizes().vec();
    if (keepdim) {
        shape[static_cast<size_t>(axis)] = 1;
    } else {
        shape.erase(shape.begin() + axis);
    }
    const int index = index_of(self.device());
    Tensor values = empty_on(shape, self.dtype(), index);
    Tensor indices = empty_on(shape, DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(dense(self));
    const AclTensorRef vr = shape.empty() ? args.tensor_0d(values) : args.tensor(values);
    const AclTensorRef ir = shape.empty() ? args.tensor_0d(indices) : args.tensor(indices);
    api.run(index, xr, axis, keepdim, vr, ir);
    return std::make_tuple(values, indices);
}

std::tuple<Tensor, Tensor> median_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    static const OpApi api("aclnnMedianDim");
    if (auto result = median_dim_on_device(self, dim, keepdim, api)) {
        return *result;
    }
    return cpu_fallback::Kernel<"median.dim", sig::median__dim>::call(self, dim, keepdim);
}

Tensor nanmedian_kernel(const Tensor& self) {
    static const OpApi api("aclnnNanMedian");
    const bool native = on_device(self) && is_native_float(self.dtype()) && api.valid() &&
                        self.dim() <= kMaxAclDims && !has_negative_stride(self) &&
                        self.numel() > 0;
    if (!native) {
        return cpu_fallback::Kernel<"nanmedian", sig::nanmedian>::call(self);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({}, self.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(dense(self));
    const AclTensorRef outr = args.tensor_0d(out);
    api.run(index, xr, outr);
    return out;
}

std::tuple<Tensor, Tensor> nanmedian_dim_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    static const OpApi api("aclnnNanMedianDim");
    if (auto result = median_dim_on_device(self, dim, keepdim, api)) {
        return *result;
    }
    return cpu_fallback::Kernel<"nanmedian.dim", sig::nanmedian__dim>::call(self, dim, keepdim);
}

// The form that writes the pair into caller-provided outputs: the values and
// their positions are the same pair the plain form returns, so the write is a
// copy into the layouts those outputs already carry.
std::tuple<Tensor, Tensor> nanmedian_dim_values_kernel(const Tensor& self, int64_t dim,
                                                       bool keepdim, Tensor& values,
                                                       Tensor& indices) {
    if (!on_device(self) || !values.device().is_privateuse1() ||
        !indices.device().is_privateuse1()) {
        return cpu_fallback::Kernel<"nanmedian.dim_values",
                                    sig::nanmedian__dim_values>::call(self, dim, keepdim, values,
                                                                      indices);
    }
    std::tuple<Tensor, Tensor> pair = nanmedian_dim_kernel(self, dim, keepdim);
    strided_copy(values, std::get<0>(pair));
    strided_copy(indices, std::get<1>(pair));
    return std::make_tuple(values, indices);
}

// -- unique -----------------------------------------------------------------

// The three-output launch: the operator reports the real number of distinct
// values through the value descriptor.  Nothing is returned when the caller
// has to take the generic path instead.
std::optional<std::tuple<Tensor, Tensor, Tensor>> unique2_on_device(
    const Tensor& self, bool sorted, bool return_inverse, bool return_counts) {
    static const OpApi api("aclnnUnique2");
    if (!on_device(self) || !api.valid() || self.dim() == 0 || self.dim() > kMaxAclDims ||
        self.numel() == 0) {
        return std::nullopt;
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const int64_t total = x.numel();
    Tensor values = empty_on({total}, self.dtype(), index);
    // The operator requires the inverse to share the input's shape whenever
    // it produces one at all, counts included.
    Tensor inverse_buf = (return_inverse || return_counts)
                             ? empty_on(x.sizes().vec(), DType::Int64, index)
                             : empty_on({0}, DType::Int64, index);
    Tensor counts_buf = return_counts ? empty_on({total}, DType::Int64, index)
                                      : empty_on({0}, DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(inverse_buf);
    const AclTensorRef cr = args.tensor(counts_buf);
    api.run_dynamic(index, xr, sorted, return_inverse, return_counts, vr, ir, cr);
    const std::vector<int64_t> real = view_shape_of(vr.ptr);
    Tensor out_values = reshaped(values, real);
    Tensor out_inverse = return_inverse ? inverse_buf : empty_on({0}, DType::Int64, index);
    Tensor out_counts = return_counts ? reshaped(counts_buf, real)
                                      : empty_on({0}, DType::Int64, index);
    return std::make_tuple(out_values, out_inverse, out_counts);
}

std::tuple<Tensor, Tensor, Tensor> unique_kernel(const Tensor& self, bool sorted,
                                                 bool return_inverse, bool return_counts) {
    if (auto result = unique2_on_device(self, sorted, return_inverse, return_counts)) {
        return *result;
    }
    return cpu_fallback::Kernel<"unique", sig::unique>::call(self, sorted, return_inverse,
                                                             return_counts);
}

std::tuple<Tensor, Tensor, Tensor> unique2_kernel(const Tensor& self, bool sorted,
                                                  bool return_inverse, bool return_counts) {
    if (auto result = unique2_on_device(self, sorted, return_inverse, return_counts)) {
        return *result;
    }
    return cpu_fallback::Kernel<"_unique2", sig::_unique2>::call(self, sorted, return_inverse,
                                                                 return_counts);
}

// The two-output launch, again deciding the value extent on the device.
std::optional<std::tuple<Tensor, Tensor>> unique_on_device(const Tensor& self, bool sorted,
                                                           bool return_inverse) {
    static const OpApi api("aclnnUnique");
    if (!on_device(self) || !api.valid() || self.dim() == 0 || self.dim() > kMaxAclDims ||
        self.numel() == 0) {
        return std::nullopt;
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const int64_t total = x.numel();
    Tensor values = empty_on({total}, self.dtype(), index);
    Tensor inverse_buf = return_inverse ? empty_on(x.sizes().vec(), DType::Int64, index)
                                        : empty_on({0}, DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(inverse_buf);
    api.run_dynamic(index, xr, sorted, return_inverse, vr, ir);
    const std::vector<int64_t> real = view_shape_of(vr.ptr);
    Tensor out_values = reshaped(values, real);
    Tensor out_inverse = return_inverse ? inverse_buf : empty_on({0}, DType::Int64, index);
    return std::make_tuple(out_values, out_inverse);
}

std::tuple<Tensor, Tensor> unique_dimless_kernel(const Tensor& self, bool sorted,
                                                 bool return_inverse) {
    if (auto result = unique_on_device(self, sorted, return_inverse)) {
        return *result;
    }
    return cpu_fallback::Kernel<"_unique", sig::_unique>::call(self, sorted, return_inverse);
}

// Distinct slices along one axis, with the inverse giving one group number per
// position on that axis.  The value and count outputs are dynamic, so their
// real extents are read back from the descriptors after the launch.
std::optional<std::tuple<Tensor, Tensor, Tensor>> unique_dim_on_device(
    const Tensor& self, int64_t dim, bool sorted, bool return_inverse, bool return_counts) {
    static const OpApi api("aclnnUniqueDim");
    if (!on_device(self) || !api.valid() || self.dim() == 0 || self.dim() > kMaxAclDims ||
        self.numel() == 0) {
        return std::nullopt;
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) return std::nullopt;
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const int64_t along = x.sizes()[axis];
    Tensor values = empty_on(x.sizes().vec(), self.dtype(), index);
    Tensor inverse_buf = return_inverse ? empty_on({along}, DType::Int64, index)
                                        : empty_on({0}, DType::Int64, index);
    Tensor counts_buf = empty_on({along}, DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(inverse_buf);
    const AclTensorRef cr = args.tensor(counts_buf);
    api.run_dynamic(index, xr, sorted, return_inverse, axis, vr, ir, cr);
    Tensor out_values = reshaped(values, view_shape_of(vr.ptr));
    Tensor out_inverse = return_inverse ? inverse_buf : empty_on({0}, DType::Int64, index);
    Tensor out_counts = return_counts ? reshaped(counts_buf, view_shape_of(cr.ptr))
                                      : empty_on({0}, DType::Int64, index);
    return std::make_tuple(out_values, out_inverse, out_counts);
}

std::tuple<Tensor, Tensor, Tensor> unique_dim_kernel(const Tensor& self, int64_t dim,
                                                     bool sorted, bool return_inverse,
                                                     bool return_counts) {
    if (auto result = unique_dim_on_device(self, dim, sorted, return_inverse, return_counts)) {
        return *result;
    }
    return cpu_fallback::Kernel<"unique_dim", sig::unique_dim>::call(
        self, dim, sorted, return_inverse, return_counts);
}

// The consecutive variant keeps the first slice of every run instead of the
// first slice of every distinct value.
std::optional<std::tuple<Tensor, Tensor, Tensor>> unique_dim_consecutive_on_device(
    const Tensor& self, int64_t dim, bool return_inverse, bool return_counts) {
    static const OpApi api("aclnnUniqueConsecutive");
    if (!on_device(self) || !api.valid() || self.dim() == 0 || self.dim() > kMaxAclDims ||
        self.numel() == 0) {
        return std::nullopt;
    }
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) return std::nullopt;
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const int64_t along = x.sizes()[axis];
    Tensor values = empty_on(x.sizes().vec(), self.dtype(), index);
    Tensor inverse_buf = return_inverse ? empty_on({along}, DType::Int64, index)
                                        : empty_on({0}, DType::Int64, index);
    Tensor counts_buf = return_counts ? empty_on({along}, DType::Int64, index)
                                      : empty_on({0}, DType::Int64, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(inverse_buf);
    const AclTensorRef cr = args.tensor(counts_buf);
    api.run_dynamic(index, xr, return_inverse, return_counts, axis, vr, ir, cr);
    Tensor out_values = reshaped(values, view_shape_of(vr.ptr));
    Tensor out_inverse = return_inverse ? inverse_buf : empty_on({0}, DType::Int64, index);
    Tensor out_counts = return_counts ? reshaped(counts_buf, view_shape_of(cr.ptr))
                                      : empty_on({0}, DType::Int64, index);
    return std::make_tuple(out_values, out_inverse, out_counts);
}

std::tuple<Tensor, Tensor, Tensor> unique_dim_consecutive_kernel(
    const Tensor& self, int64_t dim, bool return_inverse, bool return_counts) {
    if (auto result = unique_dim_consecutive_on_device(self, dim, return_inverse, return_counts)) {
        return *result;
    }
    return cpu_fallback::Kernel<"unique_dim_consecutive", sig::unique_dim_consecutive>::call(
        self, dim, return_inverse, return_counts);
}

// -- kthvalue ----------------------------------------------------------------

// The k-th smallest value along ``dim`` together with its position.  Both
// outputs are dense in the reduced shape; the rank-one case is the only one
// left to the host, where the range checks read more naturally.
std::tuple<Tensor, Tensor> kthvalue_kernel(const Tensor& self, int64_t k, int64_t dim,
                                           bool keepdim) {
    static const OpApi api("aclnnKthvalue");
    aclDataType probe = ACL_DT_UNDEFINED;
    if (!on_device(self) || !api.valid() || self.dim() == 0 || self.dim() > kMaxAclDims ||
        !acl_dtype_of(self.dtype(), &probe) || self.dtype() == DType::Bool) {
        return cpu_fallback::Kernel<"kthvalue", sig::kthvalue>::call(self, k, dim, keepdim);
    }
    const int64_t rank = self.dim();
    dim = dim < 0 ? dim + rank : dim;
    if (dim < 0 || dim >= rank || k < 1 || k > self.size(dim)) {
        return cpu_fallback::Kernel<"kthvalue", sig::kthvalue>::call(self, k, dim, keepdim);
    }
    std::vector<int64_t> shape = self.sizes().vec();
    if (keepdim) {
        shape[static_cast<size_t>(dim)] = 1;
    } else {
        shape.erase(shape.begin() + dim);
    }
    const int index = index_of(self.device());
    Tensor values = empty_on(shape, self.dtype(), index);
    Tensor indices = empty_on(shape, DType::Int64, index);
    if (values.numel() == 0) return std::make_tuple(values, indices);
    AclArgs args;
    const AclTensorRef xr = args.tensor(dense(self));
    const AclTensorRef vr = args.tensor(values);
    const AclTensorRef ir = args.tensor(indices);
    api.run(index, xr, k, dim, keepdim, vr, ir);
    return std::make_tuple(values, indices);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUSelectKernels) {
    m.impl("masked_select", static_cast<sig::masked_select*>(&masked_select_kernel));
    m.impl("nonzero", static_cast<sig::nonzero*>(&nonzero_kernel));
    m.impl("one_hot", static_cast<sig::one_hot*>(&one_hot_kernel));
    m.impl("bincount", static_cast<sig::bincount*>(&bincount_kernel));
    m.impl("_convert_indices_from_coo_to_csr",
           static_cast<sig::_convert_indices_from_coo_to_csr*>(&coo_to_csr_kernel));
    m.impl("count_nonzero", static_cast<sig::count_nonzero*>(&count_nonzero_kernel));
    m.impl("unique", static_cast<sig::unique*>(&unique_kernel));
    m.impl("median", static_cast<sig::median*>(&median_kernel));
    m.impl("median.dim", static_cast<sig::median__dim*>(&median_dim_kernel));
    m.impl("nanmedian", static_cast<sig::nanmedian*>(&nanmedian_kernel));
    m.impl("nanmedian.dim", static_cast<sig::nanmedian__dim*>(&nanmedian_dim_kernel));
    m.impl("nanmedian.dim_values",
           static_cast<sig::nanmedian__dim_values*>(&nanmedian_dim_values_kernel));
    m.impl("_unique2", static_cast<sig::_unique2*>(&unique2_kernel));
    m.impl("_unique", static_cast<sig::_unique*>(&unique_dimless_kernel));
    m.impl("unique_dim", static_cast<sig::unique_dim*>(&unique_dim_kernel));
    m.impl("unique_dim_consecutive",
           static_cast<sig::unique_dim_consecutive*>(&unique_dim_consecutive_kernel));
    m.impl("kthvalue", static_cast<sig::kthvalue*>(&kthvalue_kernel));
}

} // namespace npu
} // namespace tensorplay
