// Shape, layout and view operators: expand/broadcast_to, diagonal, diag,
// diag_embed, trace, tril/triu, roll, repeat, constant padding and im2col.
//
// The view operators (expand, diagonal) only rearrange sizes and strides on
// host metadata and run no device work, exactly as their host counterparts
// do; the materialising ones launch an Ascend operator.

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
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

bool on_device(const Tensor& t) { return t.device().is_privateuse1(); }

Tensor dense(const Tensor& t) { return t.is_contiguous() ? t : contiguous_on_device(t); }

std::string fmt_dims(const std::vector<int64_t>& dims) {
    std::string text = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i) text += ", ";
        text += std::to_string(dims[i]);
    }
    text += "]";
    return text;
}

int64_t wrap_dim(int64_t dim, int64_t ndim) {
    const int64_t min = -ndim;
    const int64_t max = ndim - 1;
    TP_CHECK(dim >= min && dim <= max, "Dimension out of range (expected to be in range of [", min,
             ", ", max, "], but got ", dim, ")");
    return dim < 0 ? dim + ndim : dim;
}

// -- expand / broadcast_to --------------------------------------------------

// The expand geometry the host implementation computes: align the source to
// the right, stretch singleton (and newly added) dimensions with a zero
// stride, and reject sizes the source cannot reach.  A ``-1`` keeps an
// existing extent.  The result is a view over the same storage.
Tensor expand_impl(const Tensor& self, const std::vector<int64_t>& size) {
    const int64_t ndim = self.dim();
    const int64_t new_ndim = static_cast<int64_t>(size.size());
    TP_CHECK(new_ndim >= ndim,
             "expand(", fmt_dims(static_cast<std::vector<int64_t>>(self.shape())),
             ", size=", fmt_dims(size), "): the number of sizes provided (", new_ndim,
             ") must be greater or equal to the number of dimensions in the tensor (", ndim, ")");

    std::vector<int64_t> new_sizes(size);
    std::vector<int64_t> new_strides(static_cast<size_t>(new_ndim), 0);
    if (ndim == 0) return self.as_strided(new_sizes, new_strides);

    for (int64_t i = new_ndim - 1; i >= 0; --i) {
        const int64_t offset = new_ndim - 1 - i;
        const int64_t dim = ndim - 1 - offset;
        int64_t sz = dim >= 0 ? self.size(dim) : 1;
        int64_t stride = dim >= 0 ? self.stride(dim) : new_sizes[i + 1] * new_strides[i + 1];
        int64_t target = new_sizes[i];
        if (target == -1) {
            TP_CHECK(dim >= 0, "The expanded size of the tensor (-1) isn't allowed in a leading, "
                               "non-existing dimension ", i);
            target = sz;
        }
        if (sz != target) {
            TP_CHECK(sz == 1,
                     "The expanded size of the tensor (", target,
                     ") must match the existing size (", sz, ") at non-singleton dimension ", i,
                     ".  Target sizes: ", fmt_dims(size),
                     ".  Tensor sizes: ", fmt_dims(static_cast<std::vector<int64_t>>(self.shape())));
            sz = target;
            stride = 0;
        }
        new_sizes[i] = sz;
        new_strides[i] = stride;
    }
    return self.as_strided(new_sizes, new_strides);
}

Tensor expand_kernel(const Tensor& self, const std::vector<int64_t>& size, bool implicit) {
    (void)implicit;
    return expand_impl(self, size);
}

Tensor broadcast_to_kernel(const Tensor& self, const std::vector<int64_t>& size) {
    return expand_impl(self, size);
}

// -- broadcast_tensors ------------------------------------------------------

// The common shape of the operands, then one view per operand: an operand
// already at that shape is returned untouched, the rest are stretched with
// zero strides.  Shape mismatches raise through the shared broadcast rule.
std::vector<Tensor> broadcast_tensors_kernel(const std::vector<Tensor>& tensors) {
    std::vector<int64_t> shape;
    for (const Tensor& t : tensors) {
        shape = broadcast_shapes(shape, t.sizes().vec());
    }
    std::vector<Tensor> outs;
    outs.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        if (t.sizes().vec() == shape) {
            outs.push_back(t);
            continue;
        }
        outs.push_back(expand_impl(t, shape));
    }
    return outs;
}

// -- diagonal ---------------------------------------------------------------

// Sizes, strides and storage offset of the diagonal view, following the host
// implementation.  The last dimension of the result walks the original two
// diagonal axes together.
void diagonal_view(const Tensor& self, int64_t offset, int64_t dim1, int64_t dim2,
                   std::vector<int64_t>* sizes, std::vector<int64_t>* strides,
                   int64_t* view_offset) {
    const int64_t ndim = self.dim();
    const int64_t dim1_raw = dim1, dim2_raw = dim2;
    dim1 = wrap_dim(dim1, ndim);
    dim2 = wrap_dim(dim2, ndim);
    TP_CHECK(dim1 != dim2, "diagonal dimensions cannot be identical ", dim1_raw, ", ", dim2_raw);
    const int64_t size1 = self.size(dim1);
    const int64_t size2 = self.size(dim2);
    const int64_t stride1 = self.stride(dim1);
    const int64_t stride2 = self.stride(dim2);

    sizes->clear();
    strides->clear();
    sizes->reserve(static_cast<size_t>(ndim - 1));
    strides->reserve(static_cast<size_t>(ndim - 1));
    for (int64_t i = 0; i < ndim; ++i) {
        if (i != dim1 && i != dim2) {
            sizes->push_back(self.size(i));
            strides->push_back(self.stride(i));
        }
    }

    int64_t diag_size;
    int64_t new_offset = static_cast<int64_t>(self.impl()->storage_offset());
    if (offset >= 0) {
        diag_size = offset < size2 ? std::min(size1, size2 - offset) : 0;
        if (diag_size != 0) new_offset += offset * stride2;
    } else if (offset == std::numeric_limits<int64_t>::min()) {
        diag_size = 0;
    } else {
        const int64_t offset_abs = -offset;
        diag_size = offset_abs < size1 ? std::min(size1 - offset_abs, size2) : 0;
        if (diag_size != 0) new_offset += offset_abs * stride1;
    }
    sizes->push_back(diag_size);
    strides->push_back(stride1 + stride2);
    *view_offset = new_offset;
}

Tensor diagonal_kernel(const Tensor& self, int64_t offset, int64_t dim1, int64_t dim2) {
    std::vector<int64_t> sizes, strides;
    int64_t view_offset = 0;
    diagonal_view(self, offset, dim1, dim2, &sizes, &strides, &view_offset);
    return self.as_strided(sizes, strides, view_offset);
}

// -- linalg_diagonal --------------------------------------------------------

// The same view as `diagonal`, restricted to matrix axes: the two named axes
// are walked together and their diagonal becomes the last dimension.  Nothing
// moves on the device, so the result is a view of the input.
Tensor linalg_diagonal_kernel(const Tensor& A, int64_t offset, int64_t dim1,
                              int64_t dim2) {
    TP_CHECK(A.dim() >= 2, "linalg.diagonal expects tensors with at least 2 dimensions");
    return diagonal_kernel(A, offset, dim1, dim2);
}

// -- tril / triu ------------------------------------------------------------

Tensor tril_kernel(const Tensor& self, int64_t diagonal) {
    static const OpApi api("aclnnTril");
    if (!on_device(self) || self.dim() < 2 || !api.valid()) {
        return cpu_fallback::Kernel<"tril", sig::tril>::call(self, diagonal);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, diagonal, outr);
    return out;
}

Tensor triu_kernel(const Tensor& self, int64_t diagonal) {
    static const OpApi api("aclnnTriu");
    if (!on_device(self) || self.dim() < 2 || !api.valid()) {
        return cpu_fallback::Kernel<"triu", sig::triu>::call(self, diagonal);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, diagonal, outr);
    return out;
}

Tensor& tril__kernel(Tensor& self, int64_t diagonal) {
    static const OpApi api("aclnnInplaceTril");
    if (!on_device(self) || self.dim() < 2 || !api.valid()) {
        return cpu_fallback::Kernel<"tril_", sig::tril_>::call(self, diagonal);
    }
    if (self.is_contiguous()) {
        if (self.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        api.run(index_of(self.device()), selfr, diagonal);
        return self;
    }
    strided_copy(self, tril_kernel(self, diagonal));
    return self;
}

Tensor& triu__kernel(Tensor& self, int64_t diagonal) {
    static const OpApi api("aclnnInplaceTriu");
    if (!on_device(self) || self.dim() < 2 || !api.valid()) {
        return cpu_fallback::Kernel<"triu_", sig::triu_>::call(self, diagonal);
    }
    if (self.is_contiguous()) {
        if (self.numel() == 0) return self;
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        api.run(index_of(self.device()), selfr, diagonal);
        return self;
    }
    strided_copy(self, triu_kernel(self, diagonal));
    return self;
}

// -- roll -------------------------------------------------------------------

// A roll by a whole extent leaves the dimension in place; the remainder is
// what the operator rotates.  Axes named twice cannot be folded into the one
// rotation the operator understands, so that case keeps the host kernel.
Tensor roll_kernel(const Tensor& self, const std::vector<int64_t>& shifts,
                   const std::vector<int64_t>& dims) {
    static const OpApi api("aclnnRoll");
    if (!on_device(self) || !api.valid() || self.dim() == 0 ||
        shifts.size() != (dims.empty() ? 1 : dims.size())) {
        return cpu_fallback::Kernel<"roll", sig::roll>::call(self, shifts, dims);
    }
    const int64_t nd = self.dim();
    std::vector<int64_t> axes;
    axes.reserve(dims.size());
    for (int64_t d : dims) {
        const int64_t axis = wrap_dim(d, nd);
        if (std::find(axes.begin(), axes.end(), axis) != axes.end()) {
            return cpu_fallback::Kernel<"roll", sig::roll>::call(self, shifts, dims);
        }
        axes.push_back(axis);
    }
    const bool flatten = dims.empty();
    if (flatten) axes.push_back(0);
    std::vector<int64_t> amounts;
    amounts.reserve(shifts.size());
    for (size_t i = 0; i < shifts.size(); ++i) {
        const int64_t extent = flatten ? self.numel() : self.size(axes[i]);
        int64_t amount = extent == 0 ? 0 : shifts[i] % extent;
        if (amount < 0) amount += extent;
        // CANN may launch a separate roll (and transpose) for each axis.
        if (amount != 0) {
            axes[amounts.size()] = axes[i];
            amounts.push_back(amount);
        }
    }
    axes.resize(amounts.size());

    const int index = index_of(self.device());
    const auto out_shape = self.sizes().vec();
    if (amounts.empty() || self.numel() == 0) {
        Tensor out = empty_on(out_shape, self.dtype(), index);
        strided_copy(out, self);
        return out;
    }
    // A roll over the whole tensor is a roll of the flattened view.
    const Tensor x = dense(self);
    const Tensor flat = flatten ? x.view({x.numel()}) : x;
    Tensor out = empty_on(flat.sizes().vec(), self.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(flat);
    const AclIntArrayRef sr = args.ints(amounts);
    const AclIntArrayRef dr = args.ints(axes);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, sr, dr, outr);
    return flatten ? out.view(out_shape) : out;
}

// -- repeat -----------------------------------------------------------------

Tensor repeat_kernel(const Tensor& self, const std::vector<int64_t>& repeats) {
    static const OpApi api("aclnnRepeat");
    const int64_t nd = self.dim();
    if (!on_device(self) || !api.valid() || static_cast<int64_t>(repeats.size()) < nd) {
        return cpu_fallback::Kernel<"repeat", sig::repeat>::call(self, repeats);
    }
    const int64_t out_rank = static_cast<int64_t>(repeats.size());
    const int64_t lead = out_rank - nd;
    std::vector<int64_t> out_shape(static_cast<size_t>(out_rank), 0);
    for (int64_t i = 0; i < out_rank; ++i) {
        const int64_t extent = i < lead ? 1 : self.size(i - lead);
        if (repeats[static_cast<size_t>(i)] < 0) {
            return cpu_fallback::Kernel<"repeat", sig::repeat>::call(self, repeats);
        }
        out_shape[static_cast<size_t>(i)] = extent * repeats[static_cast<size_t>(i)];
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(out_shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor x = dense(self);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclIntArrayRef rr = args.ints(repeats);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, rr, outr);
    return out;
}

// -- constant_pad_nd --------------------------------------------------------

Tensor constant_pad_nd_kernel(const Tensor& self, const std::vector<int64_t>& pad,
                              const Scalar& value) {
    static const OpApi api("aclnnConstantPadNd");
    if (!on_device(self) || !api.valid() || pad.size() % 2 != 0 ||
        static_cast<int64_t>(pad.size()) / 2 > self.dim()) {
        return cpu_fallback::Kernel<"constant_pad_nd", sig::constant_pad_nd>::call(self, pad,
                                                                                    value);
    }
    std::vector<int64_t> out_shape = self.sizes().vec();
    for (size_t i = 0; i < pad.size() / 2; ++i) {
        const int64_t dim = self.dim() - 1 - static_cast<int64_t>(i);
        out_shape[static_cast<size_t>(dim)] += pad[2 * i] + pad[2 * i + 1];
        if (out_shape[static_cast<size_t>(dim)] < 0) {
            return cpu_fallback::Kernel<"constant_pad_nd", sig::constant_pad_nd>::call(self, pad,
                                                                                        value);
        }
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(out_shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor x = dense(self);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclIntArrayRef pr = args.ints(pad);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, pr, args.scalar(value, self.dtype()), outr);
    return out;
}

// The adjoint of a constant pad reuses the pad with the opposite sign: the
// region the forward copied maps back to the same indexes, positive widths
// crop and negative widths zero-fill.
Tensor constant_pad_nd_backward_kernel(const Tensor& grad_output,
                                       const std::vector<int64_t>& pad) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"constant_pad_nd_backward",
                                    sig::constant_pad_nd_backward>::call(grad_output, pad);
    };
    if (!on_device(grad_output) || pad.size() % 2 != 0 ||
        static_cast<int64_t>(pad.size()) / 2 > grad_output.dim()) {
        return host();
    }
    std::vector<int64_t> opposite(pad.size());
    for (size_t i = 0; i < pad.size(); ++i) opposite[i] = -pad[i];
    Tensor out = constant_pad_nd_kernel(grad_output, opposite, Scalar(0));
    return out.device().is_privateuse1() ? out : host();
}

// -- replication and reflection padding -------------------------------------

// The last ``spatial`` axes grow by the two-sided widths the padding list
// names; the list runs from the innermost axis outwards.
std::optional<Tensor> pad_extend(const Tensor& self, const std::vector<int64_t>& padding,
                                 size_t spatial, const OpApi& api) {
    if (!on_device(self) || !api.valid() || padding.size() != 2 * spatial ||
        self.dim() > kMaxAclDims) {
        return std::nullopt;
    }
    const int64_t nd = self.dim();
    std::vector<int64_t> out_shape = self.sizes().vec();
    for (size_t i = 0; i < spatial; ++i) {
        const int64_t dim = nd - 1 - static_cast<int64_t>(i);
        out_shape[static_cast<size_t>(dim)] += padding[2 * i] + padding[2 * i + 1];
        if (out_shape[static_cast<size_t>(dim)] < 0) return std::nullopt;
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(out_shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor x = dense(self);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclIntArrayRef pr = args.ints(padding);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, pr, outr);
    return out;
}

// The gradient folds the padded shape back onto the operand shape.
std::optional<Tensor> pad_gradient(const Tensor& grad_output, const Tensor& self,
                                   const std::vector<int64_t>& padding, size_t spatial,
                                   const OpApi& api) {
    if (!on_device(grad_output) || !on_device(self) || !api.valid() ||
        padding.size() != 2 * spatial || self.dim() > kMaxAclDims ||
        grad_output.dtype() != self.dtype()) {
        return std::nullopt;
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor g = dense(grad_output);
    const Tensor x = dense(self);
    AclArgs args;
    const AclTensorRef gr = args.tensor(g);
    const AclTensorRef xr = args.tensor(x);
    const AclIntArrayRef pr = args.ints(padding);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, gr, xr, pr, outr);
    return out;
}

Tensor replication_pad1d_kernel(const Tensor& self, const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReplicationPad1d");
    if (auto r = pad_extend(self, padding, 1, api)) return *r;
    return cpu_fallback::Kernel<"replication_pad1d", sig::replication_pad1d>::call(self, padding);
}

Tensor replication_pad1d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                         const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReplicationPad1dBackward");
    if (auto r = pad_gradient(grad_output, self, padding, 1, api)) return *r;
    return cpu_fallback::Kernel<"replication_pad1d_backward",
                                sig::replication_pad1d_backward>::call(grad_output, self,
                                                                       padding);
}

Tensor replication_pad2d_kernel(const Tensor& self, const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReplicationPad2d");
    if (auto r = pad_extend(self, padding, 2, api)) return *r;
    return cpu_fallback::Kernel<"replication_pad2d", sig::replication_pad2d>::call(self, padding);
}

Tensor replication_pad2d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                         const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReplicationPad2dBackward");
    if (auto r = pad_gradient(grad_output, self, padding, 2, api)) return *r;
    return cpu_fallback::Kernel<"replication_pad2d_backward",
                                sig::replication_pad2d_backward>::call(grad_output, self,
                                                                       padding);
}

Tensor replication_pad3d_kernel(const Tensor& self, const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReplicationPad3d");
    if (auto r = pad_extend(self, padding, 3, api)) return *r;
    return cpu_fallback::Kernel<"replication_pad3d", sig::replication_pad3d>::call(self, padding);
}

Tensor replication_pad3d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                         const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReplicationPad3dBackward");
    if (auto r = pad_gradient(grad_output, self, padding, 3, api)) return *r;
    return cpu_fallback::Kernel<"replication_pad3d_backward",
                                sig::replication_pad3d_backward>::call(grad_output, self,
                                                                       padding);
}

Tensor reflection_pad1d_kernel(const Tensor& self, const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReflectionPad1d");
    if (auto r = pad_extend(self, padding, 1, api)) return *r;
    return cpu_fallback::Kernel<"reflection_pad1d", sig::reflection_pad1d>::call(self, padding);
}

Tensor reflection_pad1d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                        const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReflectionPad1dBackward");
    if (auto r = pad_gradient(grad_output, self, padding, 1, api)) return *r;
    return cpu_fallback::Kernel<"reflection_pad1d_backward",
                                sig::reflection_pad1d_backward>::call(grad_output, self, padding);
}

Tensor reflection_pad2d_kernel(const Tensor& self, const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReflectionPad2d");
    if (auto r = pad_extend(self, padding, 2, api)) return *r;
    return cpu_fallback::Kernel<"reflection_pad2d", sig::reflection_pad2d>::call(self, padding);
}

Tensor reflection_pad2d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                        const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReflectionPad2dBackward");
    if (auto r = pad_gradient(grad_output, self, padding, 2, api)) return *r;
    return cpu_fallback::Kernel<"reflection_pad2d_backward",
                                sig::reflection_pad2d_backward>::call(grad_output, self, padding);
}

Tensor reflection_pad3d_kernel(const Tensor& self, const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReflectionPad3d");
    if (auto r = pad_extend(self, padding, 3, api)) return *r;
    return cpu_fallback::Kernel<"reflection_pad3d", sig::reflection_pad3d>::call(self, padding);
}

Tensor reflection_pad3d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                        const std::vector<int64_t>& padding) {
    static const OpApi api("aclnnReflectionPad3dBackward");
    if (auto r = pad_gradient(grad_output, self, padding, 3, api)) return *r;
    return cpu_fallback::Kernel<"reflection_pad3d_backward",
                                sig::reflection_pad3d_backward>::call(grad_output, self, padding);
}

// -- replication/reflection padding, any spatial rank --------------------

Tensor replication_pad_nd_kernel(const Tensor& self, const std::vector<int64_t>& pad) {
    auto host = [&] {
        return cpu_fallback::Kernel<"replication_pad_nd", sig::replication_pad_nd>::call(
            self, pad);
    };
    if (pad.size() % 2 != 0) return host();
    const size_t spatial = pad.size() / 2;
    if (self.dim() < static_cast<int64_t>(spatial)) return host();
    if (spatial == 1) {
        Tensor out = replication_pad1d_kernel(self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    if (spatial == 2) {
        Tensor out = replication_pad2d_kernel(self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    if (spatial == 3) {
        Tensor out = replication_pad3d_kernel(self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    return host();
}

Tensor replication_pad_nd_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                          const std::vector<int64_t>& pad) {
    auto host = [&] {
        return cpu_fallback::Kernel<"replication_pad_nd_backward",
                                    sig::replication_pad_nd_backward>::call(
            grad_output, self, pad);
    };
    if (pad.size() % 2 != 0) return host();
    const size_t spatial = pad.size() / 2;
    if (self.dim() < static_cast<int64_t>(spatial)) return host();
    if (spatial == 1) {
        Tensor out = replication_pad1d_backward_kernel(grad_output, self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    if (spatial == 2) {
        Tensor out = replication_pad2d_backward_kernel(grad_output, self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    if (spatial == 3) {
        Tensor out = replication_pad3d_backward_kernel(grad_output, self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    return host();
}

Tensor reflection_pad_nd_kernel(const Tensor& self, const std::vector<int64_t>& pad) {
    auto host = [&] {
        return cpu_fallback::Kernel<"reflection_pad_nd", sig::reflection_pad_nd>::call(
            self, pad);
    };
    if (pad.size() % 2 != 0) return host();
    const size_t spatial = pad.size() / 2;
    if (self.dim() < static_cast<int64_t>(spatial)) return host();
    if (spatial == 1) {
        Tensor out = reflection_pad1d_kernel(self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    if (spatial == 2) {
        Tensor out = reflection_pad2d_kernel(self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    if (spatial == 3) {
        Tensor out = reflection_pad3d_kernel(self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    return host();
}

Tensor reflection_pad_nd_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                         const std::vector<int64_t>& pad) {
    auto host = [&] {
        return cpu_fallback::Kernel<"reflection_pad_nd_backward",
                                    sig::reflection_pad_nd_backward>::call(
            grad_output, self, pad);
    };
    if (pad.size() % 2 != 0) return host();
    const size_t spatial = pad.size() / 2;
    if (self.dim() < static_cast<int64_t>(spatial)) return host();
    if (spatial == 1) {
        Tensor out = reflection_pad1d_backward_kernel(grad_output, self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    if (spatial == 2) {
        Tensor out = reflection_pad2d_backward_kernel(grad_output, self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    if (spatial == 3) {
        Tensor out = reflection_pad3d_backward_kernel(grad_output, self, pad);
        return out.device().is_privateuse1() ? out : host();
    }
    return host();
}

// The circular padding wraps the innermost axes; the operator speaks the two-
// and three-axis widths, which the padding length selects.
Tensor circular_pad_nd_kernel(const Tensor& self, const std::vector<int64_t>& pad) {
    static const OpApi api2("aclnnCircularPad2d");
    static const OpApi api3("aclnnCircularPad3d");
    if (on_device(self) && pad.size() == 4 && (self.dim() == 3 || self.dim() == 4)) {
        if (auto r = pad_extend(self, pad, 2, api2)) return *r;
    }
    if (on_device(self) && pad.size() == 6 && (self.dim() == 4 || self.dim() == 5)) {
        if (auto r = pad_extend(self, pad, 3, api3)) return *r;
    }
    return cpu_fallback::Kernel<"circular_pad_nd", sig::circular_pad_nd>::call(self, pad);
}

Tensor circular_pad_nd_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                       const std::vector<int64_t>& pad) {
    static const OpApi api2("aclnnCircularPad2dBackward");
    static const OpApi api3("aclnnCircularPad3dBackward");
    if (pad.size() == 4 && (self.dim() == 3 || self.dim() == 4)) {
        if (auto r = pad_gradient(grad_output, self, pad, 2, api2)) return *r;
    }
    if (pad.size() == 6 && (self.dim() == 4 || self.dim() == 5)) {
        if (auto r = pad_gradient(grad_output, self, pad, 3, api3)) return *r;
    }
    return cpu_fallback::Kernel<"circular_pad_nd_backward", sig::circular_pad_nd_backward>::call(
        grad_output, self, pad);
}

// -- im2col -----------------------------------------------------------------

// A parameter handed over as an empty or one-element vector extends to the
// pair a two-dimensional gather reads.
std::vector<int64_t> pair_parameter(const std::vector<int64_t>& value, int64_t fill) {
    if (value.empty()) return {fill, fill};
    if (value.size() == 1) return {value[0], value[0]};
    return value;
}

Tensor im2col_kernel(const Tensor& self, const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& dilation, const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& stride) {
    static const OpApi api("aclnnIm2col");
    if (!on_device(self) || !api.valid() || self.dim() != 4 || kernel_size.size() != 2 ||
        self.numel() == 0) {
        return cpu_fallback::Kernel<"im2col", sig::im2col>::call(self, kernel_size, dilation,
                                                                 padding, stride);
    }
    const int64_t N = self.size(0);
    const int64_t C = self.size(1);
    const int64_t H = self.size(2);
    const int64_t W = self.size(3);
    const int64_t kH = kernel_size[0], kW = kernel_size[1];
    const int64_t dH = dilation.empty() ? 1 : dilation[0];
    const int64_t dW = dilation.size() > 1 ? dilation[1] : dH;
    const int64_t pH = padding.empty() ? 0 : padding[0];
    const int64_t pW = padding.size() > 1 ? padding[1] : pH;
    const int64_t sH = stride.empty() ? 1 : stride[0];
    const int64_t sW = stride.size() > 1 ? stride[1] : sH;
    const int64_t H_out = (H + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
    const int64_t W_out = (W + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
    if (H_out <= 0 || W_out <= 0) {
        return cpu_fallback::Kernel<"im2col", sig::im2col>::call(self, kernel_size, dilation,
                                                                 padding, stride);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({N, C * kH * kW, H_out * W_out}, self.dtype(), index);
    const Tensor x = dense(self);
    AclArgs args;
    const AclTensorRef xr = args.tensor_format(x, ACL_FORMAT_NCHW);
    const AclIntArrayRef kr = args.ints({kH, kW});
    const AclIntArrayRef dr = args.ints({dH, dW});
    const AclIntArrayRef pr = args.ints({pH, pW});
    const AclIntArrayRef sr = args.ints({sH, sW});
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, kr, dr, pr, sr, outr);
    return out;
}

// -- col2im ------------------------------------------------------------------

// The adjoint of the im2col gather: patches fold back into an image.
Tensor col2im_kernel(const Tensor& self, const std::vector<int64_t>& output_size,
                     const std::vector<int64_t>& kernel_size,
                     const std::vector<int64_t>& dilation,
                     const std::vector<int64_t>& padding,
                     const std::vector<int64_t>& stride) {
    static const OpApi api("aclnnIm2colBackward");
    const bool native = on_device(self) && is_native_float(self.dtype()) && self.dim() == 3 &&
                        output_size.size() == 2 && kernel_size.size() == 2 &&
                        dilation.size() == 2 && padding.size() == 2 && stride.size() == 2 &&
                        !has_negative_stride(self) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"col2im", sig::col2im>::call(
            self, output_size, kernel_size, dilation, padding, stride);
    }
    const int64_t kH = kernel_size[0], kW = kernel_size[1];
    const int64_t H = output_size[0], W = output_size[1];
    const int64_t kernel_area = kH * kW;
    if (H <= 0 || W <= 0 || self.sizes()[1] % kernel_area != 0) {
        return cpu_fallback::Kernel<"col2im", sig::col2im>::call(
            self, output_size, kernel_size, dilation, padding, stride);
    }
    const int64_t N = self.sizes()[0];
    const int64_t C = self.sizes()[1] / kernel_area;
    const int64_t OH = (H + 2 * padding[0] - (dilation[0] * (kH - 1) + 1)) / stride[0] + 1;
    const int64_t OW = (W + 2 * padding[1] - (dilation[1] * (kW - 1) + 1)) / stride[1] + 1;
    if (self.sizes()[2] != OH * OW) {
        return cpu_fallback::Kernel<"col2im", sig::col2im>::call(
            self, output_size, kernel_size, dilation, padding, stride);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({N, C, H, W}, self.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor x = dense(self);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclIntArrayRef orr = args.ints({H, W});
    const AclIntArrayRef kr = args.ints({kH, kW});
    const AclIntArrayRef dr = args.ints(dilation);
    const AclIntArrayRef pr = args.ints(padding);
    const AclIntArrayRef sr = args.ints(stride);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, orr, kr, dr, pr, sr, outr);
    return out;
}

// The gather's adjoint: the patches of the gradient fold back into an image.
// The spatial extent of that image is the trailing pair of the recorded input
// size, and the folding is the same operation col2im performs.
Tensor im2col_backward_kernel(const Tensor& grad_output,
                              const std::vector<int64_t>& input_size,
                              const std::vector<int64_t>& kernel_size,
                              const std::vector<int64_t>& dilation,
                              const std::vector<int64_t>& padding,
                              const std::vector<int64_t>& stride) {
    if (input_size.size() != 3 && input_size.size() != 4) {
        TP_THROW(ValueError,
                 "im2col_backward: expected input_size with 3 (unbatched) or 4 elements");
    }
    const std::vector<int64_t> output_size{input_size[input_size.size() - 2],
                                           input_size[input_size.size() - 1]};
    return col2im_kernel(grad_output, output_size, kernel_size,
                         pair_parameter(dilation, 1), pair_parameter(padding, 0),
                         pair_parameter(stride, 1));
}

// The folding's adjoint: the image gradient is gathered back into patches,
// which is the im2col gather itself.  The recorded input and output sizes
// only describe the folded operand and need no further use.
Tensor col2im_backward_kernel(const Tensor& grad_output,
                              const std::vector<int64_t>& input_size,
                              const std::vector<int64_t>& output_size,
                              const std::vector<int64_t>& kernel_size,
                              const std::vector<int64_t>& dilation,
                              const std::vector<int64_t>& padding,
                              const std::vector<int64_t>& stride) {
    (void)input_size;
    (void)output_size;
    return im2col_kernel(grad_output, kernel_size, pair_parameter(dilation, 1),
                         pair_parameter(padding, 0), pair_parameter(stride, 1));
}

// -- unfold backward ---------------------------------------------------------

// The adjoint of the unfold gather: the window gradients fold back onto
// ``dim``, summing where the windows overlap (``step`` below ``size``).
Tensor unfold_backward_kernel(const Tensor& grad_output,
                              const std::vector<int64_t>& input_sizes, int64_t dim,
                              int64_t size, int64_t step) {
    static const OpApi api("aclnnUnfoldGrad");
    const int64_t rank = static_cast<int64_t>(input_sizes.size());
    const bool native = on_device(grad_output) && is_native_float(grad_output.dtype()) &&
                        rank >= 1 && rank <= kMaxAclDims - 1 &&
                        grad_output.dim() == rank + 1 && dim >= 0 &&
                        dim < grad_output.dim() - 1 && size > 0 && step > 0 &&
                        !has_negative_stride(grad_output) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"unfold_backward", sig::unfold_backward>::call(
            grad_output, input_sizes, dim, size, step);
    }
    const int index = index_of(grad_output.device());
    Tensor out = empty_on(input_sizes, grad_output.dtype(), index);
    if (out.numel() == 0) return out;
    const Tensor g = dense(grad_output);
    AclArgs args;
    const AclTensorRef gr = args.tensor(g);
    const AclIntArrayRef sr = args.ints(input_sizes);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, gr, sr, dim, size, step, outr);
    return out;
}

// -- diagflat ---------------------------------------------------------------

// Flattening the input first makes the result the diagonal of a square matrix
// whose side grows with the distance of the diagonal from the corner.
Tensor diagflat_kernel(const Tensor& self, int64_t offset) {
    static const OpApi api("aclnnDiagFlat");
    if (!on_device(self) || !is_native_float(self.dtype()) || self.dim() > kMaxAclDims ||
        !api.valid()) {
        return cpu_fallback::Kernel<"diagflat", sig::diagflat>::call(self, offset);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const int64_t side = x.numel() + std::abs(offset);
    Tensor out = empty_on({side, side}, x.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, offset, outr);
    return out;
}

// -- vander -----------------------------------------------------------------

// A Vandermonde matrix of the running powers of one vector: every later
// column multiplies the previous one by the vector again, so a cumulative
// product along the row builds the powers and the ones column heads them.
Tensor vander_kernel(const Tensor& x, std::optional<int64_t> n, bool increasing) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"vander", sig::vander>::call(x, n, increasing);
    };
    const int64_t columns = n.value_or(x.dim() == 1 ? x.size(0) : 0);
    const DType dtype = promoteTypes(x.dtype(), DType::Int64);
    const bool native = on_device(x) && x.dim() == 1 && is_native_float(x.dtype()) &&
                        is_native_float(dtype) && !has_negative_stride(x) &&
                        (n.has_value() ? *n >= 0 : true) && x.numel() > 0;
    if (!native) return host();
    Tensor result = Tensor::ones({x.size(0), std::min<int64_t>(columns, 1)}, dtype,
                                 x.device(), false);
    if (columns > 1) {
        Tensor powers = Tensor::cumprod(x.unsqueeze(1).expand({x.size(0), columns - 1}), 1,
                                        dtype);
        result = Tensor::cat({result, powers}, 1);
    }
    return increasing ? result : result.flip({1});
}

// The increasing-left form of the same matrix.
Tensor linalg_vander_kernel(const Tensor& x, std::optional<int64_t> n) {
    return vander_kernel(x, n, true);
}

// -- diag / trace -----------------------------------------------------------

Tensor diag_kernel(const Tensor& self, int64_t diagonal) {
    static const OpApi api("aclnnDiag");
    if (!on_device(self) || !api.valid() || self.dim() < 1 || self.dim() > 2) {
        return cpu_fallback::Kernel<"diag", sig::diag>::call(self, diagonal);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    std::vector<int64_t> out_shape;
    if (self.dim() == 1) {
        const int64_t side = self.size(0) + std::abs(diagonal);
        out_shape = {side, side};
    } else {
        const int64_t rows = self.size(0);
        const int64_t cols = self.size(1);
        int64_t length = 0;
        if (diagonal >= 0 && diagonal < cols) {
            length = std::min(rows, cols - diagonal);
        } else if (diagonal < 0 && diagonal > -rows) {
            length = std::min(rows + diagonal, cols);
        }
        out_shape = {length};
    }
    Tensor out = empty_on(out_shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, diagonal, outr);
    return out;
}

// The diagonal sum of a two-dimensional operand, square or not: the device
// operator reads the main diagonal up to the shorter extent, so one launch
// answers both shapes.  An integral operand is summed into the wider integer
// the device operator reports, exactly as the summing reduction does.
Tensor trace_kernel(const Tensor& self) {
    static const OpApi api("aclnnTrace");
    if (!on_device(self) || !api.valid() || self.dim() != 2) {
        return cpu_fallback::Kernel<"trace", sig::trace>::call(self);
    }
    const DType dtype = self.dtype();
    const bool float_total = is_native_float(dtype);
    if (!float_total && !(isIntegralType(dtype, true) || dtype == DType::Bool)) {
        return cpu_fallback::Kernel<"trace", sig::trace>::call(self);
    }
    const int index = index_of(self.device());
    const DType out_dtype = float_total ? dtype : DType::Int64;
    const Tensor x = dense(self);
    Tensor out = empty_on({}, out_dtype, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor_0d(out);
    api.run(index, xr, outr);
    return out;
}

// -- diagonal backward ------------------------------------------------------

Tensor diagonal_backward_kernel(const Tensor& grad, const std::vector<int64_t>& input_sizes,
                                int64_t offset, int64_t dim1, int64_t dim2) {
    static const OpApi zero_api("aclnnInplaceZero");
    if (!on_device(grad) || !zero_api.valid()) {
        return cpu_fallback::Kernel<"diagonal_backward", sig::diagonal_backward>::call(
            grad, input_sizes, offset, dim1, dim2);
    }
    const int index = index_of(grad.device());
    Tensor out = empty_on(input_sizes, grad.dtype(), index);
    {
        AclArgs args;
        zero_api.run(index, args.tensor(out));
    }
    std::vector<int64_t> sizes, strides;
    int64_t view_offset = 0;
    diagonal_view(out, offset, dim1, dim2, &sizes, &strides, &view_offset);
    Tensor view = out.as_strided(sizes, strides, view_offset);
    if (view.numel() != grad.numel()) {
        return cpu_fallback::Kernel<"diagonal_backward", sig::diagonal_backward>::call(
            grad, input_sizes, offset, dim1, dim2);
    }
    strided_copy(view, grad.reshape(sizes));
    return out;
}

Tensor trace_backward_kernel(const Tensor& grad, const std::vector<int64_t>& sizes) {
    static const OpApi expand_api("aclnnExpand");
    static const OpApi tril_api("aclnnTril");
    if (!on_device(grad) || !expand_api.valid() || !tril_api.valid() || sizes.size() != 2) {
        return cpu_fallback::Kernel<"trace_backward", sig::trace_backward>::call(grad, sizes);
    }
    const int index = index_of(grad.device());
    Tensor expanded = empty_on(sizes, grad.dtype(), index);
    if (expanded.numel() == 0) return expanded;
    {
        AclArgs args;
        const AclTensorRef gr = args.tensor(grad);
        const AclIntArrayRef sr = args.ints(sizes);
        const AclTensorRef outr = args.tensor(expanded);
        expand_api.run(index, gr, sr, outr);
    }
    Tensor out = empty_on(sizes, grad.dtype(), index);
    {
        AclArgs args;
        const AclTensorRef xr = args.tensor(expanded);
        const AclTensorRef outr = args.tensor(out);
        tril_api.run(index, xr, int64_t(0), outr);
    }
    return out;
}

// -- diag_embed -------------------------------------------------------------

// Sizes of the matrix ``diag_embed`` builds: the last axis of the input is
// replaced by two square extents at the two named axes, exactly as the host
// implementation lays them out.
Tensor diag_embed_kernel(const Tensor& self, int64_t offset, int64_t dim1, int64_t dim2) {
    static const OpApi zero_api("aclnnInplaceZero");
    if (!on_device(self) || self.dim() < 1 || !zero_api.valid()) {
        return cpu_fallback::Kernel<"diag_embed", sig::diag_embed>::call(self, offset, dim1, dim2);
    }
    const int64_t n_dims = self.dim() + 1;
    dim1 = wrap_dim(dim1, n_dims);
    dim2 = wrap_dim(dim2, n_dims);
    TP_CHECK(dim1 != dim2, "diagonal dimensions cannot be identical ", dim1, ", ", dim2);
    const int64_t new_dim_len = std::abs(offset) + self.size(-1);
    std::vector<int64_t> sizes = self.sizes().vec();
    sizes.pop_back();
    sizes.insert(sizes.begin() + std::min(dim1, dim2), new_dim_len);
    sizes.insert(sizes.begin() + std::max(dim1, dim2), new_dim_len);

    const int index = index_of(self.device());
    Tensor out = empty_on(sizes, self.dtype(), index);
    {
        AclArgs args;
        zero_api.run(index, args.tensor(out));
    }
    std::vector<int64_t> view_sizes, view_strides;
    int64_t view_offset = 0;
    diagonal_view(out, offset, dim1, dim2, &view_sizes, &view_strides, &view_offset);
    Tensor view = out.as_strided(view_sizes, view_strides, view_offset);
    if (view.numel() != self.numel()) {
        return cpu_fallback::Kernel<"diag_embed", sig::diag_embed>::call(self, offset, dim1, dim2);
    }
    strided_copy(view, dense(self));
    return out;
}

// A dense copy of the operand in fresh storage: same sizes, contiguous
// strides, no aliasing with the source.
Tensor copy_of(const Tensor& t) {
    Tensor out = empty_on(t.sizes().vec(), t.dtype(), index_of(t.device()));
    if (out.numel() != 0) strided_copy(out, dense(t));
    return out;
}

// -- scatter into a slice ---------------------------------------------------

// The source must match the destination slice element for element; a smaller
// or larger source is refused rather than broadcast.
void check_scatter_source(const Tensor& target, const Tensor& src) {
    if (target.sizes().vec() != src.sizes().vec()) {
        TP_THROW(RuntimeError, "expected src to have a size equal to the target slice");
    }
}

// A fresh dense copy of the operand with one index along an axis replaced by
// the source.
Tensor select_scatter_kernel(const Tensor& self, const Tensor& src, int64_t dim,
                             int64_t index) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"select_scatter", sig::select_scatter>::call(self, src, dim,
                                                                                  index);
    };
    if (!on_device(self) || !on_device(src) || self.dim() == 0) return host();
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim() || index < -self.size(axis) ||
        index >= self.size(axis)) {
        return host();
    }
    Tensor out = copy_of(self);
    Tensor target = out.select(axis, index);
    check_scatter_source(target, src);
    target.copy_(src);
    return out;
}

// The same replacement over the span an axis slice selects, honouring a
// positive step.  Out-of-range ends clamp to the axis, as the host does.
Tensor slice_scatter_kernel(const Tensor& self, const Tensor& src, int64_t dim,
                            std::optional<int64_t> start, std::optional<int64_t> end,
                            int64_t step) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"slice_scatter", sig::slice_scatter>::call(
            self, src, dim, start, end, step);
    };
    if (!on_device(self) || !on_device(src) || self.dim() == 0 || step <= 0) return host();
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) return host();
    const int64_t length = self.size(axis);
    int64_t begin = start.value_or(0);
    int64_t finish = end.value_or(length);
    if (begin < 0) begin += length;
    if (finish < 0) finish += length;
    begin = std::max<int64_t>(0, std::min<int64_t>(begin, length));
    finish = std::max<int64_t>(0, std::min<int64_t>(finish, length));
    if (finish < begin) finish = begin;
    Tensor out = copy_of(self);
    Tensor target = out.slice(axis, begin, finish, step);
    check_scatter_source(target, src);
    target.copy_(src);
    return out;
}

// The same replacement over one diagonal of a fresh copy.
Tensor diagonal_scatter_kernel(const Tensor& self, const Tensor& src, int64_t offset,
                               int64_t dim1, int64_t dim2) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"diagonal_scatter", sig::diagonal_scatter>::call(
            self, src, offset, dim1, dim2);
    };
    if (!on_device(self) || !on_device(src) || self.dim() < 2) return host();
    const int64_t d1 = dim1 < 0 ? dim1 + self.dim() : dim1;
    const int64_t d2 = dim2 < 0 ? dim2 + self.dim() : dim2;
    if (d1 < 0 || d2 < 0 || d1 >= self.dim() || d2 >= self.dim() || d1 == d2) return host();
    Tensor out = copy_of(self);
    Tensor target = out.diagonal(offset, d1, d2);
    check_scatter_source(target, src);
    target.copy_(src);
    return out;
}

// -- block_diag -------------------------------------------------------------

// Rectangular blocks laid along the diagonal of a zero matrix, each block
// written into its own window.  A vector is a single row and a scalar is a
// one-cell block; the result type is the promotion of every block.
Tensor block_diag_kernel(const std::vector<Tensor>& tensors) {
    if (tensors.empty()) {
        // An empty call answers a (1, 0) placeholder of the default floating
        // type on the host, which is what the reference behavior returns.
        return Tensor::empty(std::vector<int64_t>{1, 0},
                             std::optional<DType>(DType::Float32), std::nullopt, false);
    }
    const Device& device = tensors[0].device();
    DType out_dtype = tensors[0].dtype();
    int64_t rows = 0, cols = 0;
    std::vector<Tensor> blocks;
    blocks.reserve(tensors.size());
    for (size_t idx = 0; idx < tensors.size(); ++idx) {
        const Tensor& t = tensors[idx];
        if (!on_device(t) || !(t.device() == device) || t.dim() > 2) {
            return cpu_fallback::Kernel<"block_diag", sig::block_diag>::call(tensors);
        }
        out_dtype = promoteTypes(out_dtype, t.dtype());
        Tensor b = t;
        if (t.dim() == 0) b = t.reshape({1, 1});
        if (t.dim() == 1) b = t.unsqueeze(0);
        rows += b.size(0);
        cols += b.size(1);
        blocks.push_back(b);
    }
    if (!is_native_float(out_dtype)) {
        return cpu_fallback::Kernel<"block_diag", sig::block_diag>::call(tensors);
    }
    Tensor out = Tensor::zeros({rows, cols}, out_dtype, device, false);
    int64_t off0 = 0, off1 = 0;
    for (const Tensor& b : blocks) {
        Tensor window = out.slice(0, off0, off0 + b.size(0))
                            .slice(1, off1, off1 + b.size(1));
        if (window.numel() != 0) window.copy_(b);
        off0 += b.size(0);
        off1 += b.size(1);
    }
    return out;
}

// -- flip -------------------------------------------------------------------

// Reversing an axis has no arithmetic; an empty axis set answers a copy of the
// operand.  Repeated axes are refused the same way the host implementation
// refuses them.
Tensor flip_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
    static const OpApi api("aclnnFlip");
    const bool native = on_device(self) && is_native_float(self.dtype()) && api.valid() &&
                        self.dim() <= kMaxAclDims && !has_negative_stride(self);
    if (!native) {
        return cpu_fallback::Kernel<"flip", sig::flip>::call(self, dims);
    }
    if (dims.empty()) {
        return copy_of(self);
    }
    std::vector<int64_t> axes;
    axes.reserve(dims.size());
    for (int64_t d : dims) {
        if (d < 0) d += self.dim();
        if (d < 0 || d >= self.dim()) {
            return cpu_fallback::Kernel<"flip", sig::flip>::call(self, dims);
        }
        axes.push_back(d);
    }
    std::sort(axes.begin(), axes.end());
    if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) {
        return cpu_fallback::Kernel<"flip", sig::flip>::call(self, dims);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclIntArrayRef dimsr = args.ints(axes);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, dimsr, outr);
    return out;
}

// -- diff -------------------------------------------------------------------

// Forward differences along one axis: each round subtracts the axis shifted by
// one from the axis itself, so the extent shrinks by one per round.  A sample
// prepended or appended to the axis joins the operand before differencing, and
// the request is clamped to the number of elements along that axis.
Tensor diff_kernel(const Tensor& self, int64_t n, int64_t dim,
                   const std::optional<Tensor>& prepend,
                   const std::optional<Tensor>& append) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"diff", sig::diff>::call(self, n, dim, prepend, append);
    };
    auto extra_ok = [&self](const std::optional<Tensor>& extra) {
        return !extra || (on_device(*extra) && extra->dtype() == self.dtype() &&
                          extra->dim() == self.dim() && !has_negative_stride(*extra));
    };
    const bool native = on_device(self) && is_native_float(self.dtype()) && n >= 0 &&
                        self.dim() >= 1 && self.dim() <= kMaxAclDims &&
                        !has_negative_stride(self) && extra_ok(prepend) && extra_ok(append);
    if (!native) return host();
    const int64_t axis = dim < 0 ? dim + self.dim() : dim;
    if (axis < 0 || axis >= self.dim()) return host();
    if (n == 0) return copy_of(self);

    Tensor operand = self;
    if (prepend || append) {
        std::vector<Tensor> pieces;
        if (prepend) pieces.push_back(*prepend);
        pieces.push_back(self);
        if (append) pieces.push_back(*append);
        operand = Tensor::cat(pieces, axis);
        if (!on_device(operand)) return host();
    }
    const int64_t rounds = n < operand.size(axis) ? n : operand.size(axis);
    Tensor result = operand;
    for (int64_t i = 0; i < rounds; ++i) {
        const int64_t len = result.size(axis) - 1;
        result = result.slice(axis, 1, len + 1) - result.slice(axis, 0, len);
        if (!on_device(result)) return host();
    }
    return result;
}

// -- rot90 ------------------------------------------------------------------

// Quarter turns inside the plane spanned by two axes: an odd count reverses
// one of the axes before the two are exchanged, so the result is a view whose
// strides simply swap.  Four turns (and none) answer a dense copy.
Tensor rot90_kernel(const Tensor& self, int64_t k, const std::vector<int64_t>& dims) {
    const bool native = on_device(self) && is_native_float(self.dtype()) &&
                        self.dim() >= 2 && self.dim() <= kMaxAclDims &&
                        !has_negative_stride(self) && dims.size() == 2;
    if (!native) return cpu_fallback::Kernel<"rot90", sig::rot90>::call(self, k, dims);
    int64_t dim0 = dims[0] < 0 ? dims[0] + self.dim() : dims[0];
    int64_t dim1 = dims[1] < 0 ? dims[1] + self.dim() : dims[1];
    if (dim0 < 0 || dim1 < 0 || dim0 >= self.dim() || dim1 >= self.dim() || dim0 == dim1) {
        return cpu_fallback::Kernel<"rot90", sig::rot90>::call(self, k, dims);
    }
    switch ((4 + (k % 4)) % 4) {
        case 1: return flip_kernel(self, {dim1}).transpose(dim0, dim1);
        case 2: return flip_kernel(self, {dim0, dim1});
        case 3: return flip_kernel(self, {dim0}).transpose(dim0, dim1);
        default: return copy_of(self);
    }
}

// -- channel_shuffle --------------------------------------------------------

Tensor channel_shuffle_kernel(const Tensor& self, int64_t groups) {
    static const OpApi api("aclnnChannelShuffle");
    const bool native = on_device(self) && is_native_float(self.dtype()) && api.valid() &&
                        self.dim() >= 3 && self.dim() <= kMaxAclDims &&
                        !has_negative_stride(self) && groups > 0 &&
                        self.sizes()[1] % groups == 0;
    if (!native) {
        return cpu_fallback::Kernel<"channel_shuffle", sig::channel_shuffle>::call(self, groups);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, groups, outr);
    return out;
}

// -- pixel shuffle / unshuffle -----------------------------------------------

// The channel axis splits into the block position and the pixels; a split of
// the spatial axes then interleaves the blocks.  The split is a view, the
// interleave a permutation, and the merge a materialising reshape, so the
// whole rearrangement stays on the device.
Tensor pixel_shuffle_kernel(const Tensor& self, int64_t upscale_factor) {
    const int64_t rank = self.dim();
    const bool factor_ok =
        upscale_factor > 0 && upscale_factor <= std::numeric_limits<int64_t>::max() / upscale_factor;
    const bool native =
        on_device(self) && rank >= 3 && factor_ok &&
        self.sizes()[static_cast<size_t>(rank - 3)] % (upscale_factor * upscale_factor) == 0;
    if (!native) {
        return cpu_fallback::Kernel<"pixel_shuffle", sig::pixel_shuffle>::call(
            self, upscale_factor);
    }
    const std::vector<int64_t> sizes = self.sizes().vec();
    const int64_t factor_squared = upscale_factor * upscale_factor;
    const int64_t channels = sizes[static_cast<size_t>(rank - 3)] / factor_squared;
    const int64_t height = sizes[static_cast<size_t>(rank - 2)];
    const int64_t width = sizes[static_cast<size_t>(rank - 1)];
    const int64_t batch = rank - 3;
    std::vector<int64_t> viewed(sizes.begin(), sizes.end() - 3);
    viewed.insert(viewed.end(), {channels, upscale_factor, upscale_factor, height, width});
    std::vector<int64_t> perm;
    for (int64_t d = 0; d < batch; ++d) perm.push_back(d);
    perm.insert(perm.end(), {batch, batch + 3, batch + 1, batch + 4, batch + 2});
    std::vector<int64_t> shape(sizes.begin(), sizes.end() - 3);
    shape.insert(shape.end(), {channels, height * upscale_factor, width * upscale_factor});
    return self.contiguous().view(viewed).permute(perm).reshape(shape);
}

Tensor pixel_unshuffle_kernel(const Tensor& self, int64_t downscale_factor) {
    const int64_t rank = self.dim();
    const bool native =
        on_device(self) && rank >= 3 && downscale_factor > 0 &&
        self.sizes()[static_cast<size_t>(rank - 2)] % downscale_factor == 0 &&
        self.sizes()[static_cast<size_t>(rank - 1)] % downscale_factor == 0;
    if (!native) {
        return cpu_fallback::Kernel<"pixel_unshuffle", sig::pixel_unshuffle>::call(
            self, downscale_factor);
    }
    const std::vector<int64_t> sizes = self.sizes().vec();
    const int64_t channels = sizes[static_cast<size_t>(rank - 3)];
    const int64_t height = sizes[static_cast<size_t>(rank - 2)] / downscale_factor;
    const int64_t width = sizes[static_cast<size_t>(rank - 1)] / downscale_factor;
    const int64_t batch = rank - 3;
    std::vector<int64_t> viewed(sizes.begin(), sizes.end() - 3);
    viewed.insert(viewed.end(), {channels, height, downscale_factor, width, downscale_factor});
    std::vector<int64_t> perm;
    for (int64_t d = 0; d < batch; ++d) perm.push_back(d);
    perm.insert(perm.end(), {batch, batch + 2, batch + 4, batch + 1, batch + 3});
    std::vector<int64_t> shape(sizes.begin(), sizes.end() - 3);
    shape.insert(shape.end(), {channels * downscale_factor * downscale_factor, height, width});
    return self.contiguous().view(viewed).permute(perm).reshape(shape);
}

// -- stack ------------------------------------------------------------------

Tensor stack_kernel(const std::vector<Tensor>& tensors, int64_t dim) {
    static const OpApi stack_api("aclnnStack");
    static const OpApi cat_api("aclnnCat");
    if (tensors.empty()) {
        return cpu_fallback::Kernel<"stack", sig::stack>::call(tensors, dim);
    }
    DType dtype = tensors[0].dtype();
    for (const Tensor& t : tensors) {
        dtype = promoteTypes(dtype, t.dtype());
    }
    const bool scalar_inputs = tensors[0].dim() == 0;
    aclDataType acl_dt = ACL_DT_UNDEFINED;
    bool native = (scalar_inputs ? cat_api.valid() : stack_api.valid()) &&
                  acl_dtype_of(dtype, &acl_dt) &&
                  tensors[0].dim() + 1 <= kMaxAclDims;
    for (const Tensor& t : tensors) {
        native = native && on_device(t) && t.sizes().vec() == tensors[0].sizes().vec() &&
                 !has_negative_stride(t);
    }
    const int64_t rank = tensors[0].dim() + 1;
    int64_t axis = dim < 0 ? dim + rank : dim;
    native = native && axis >= 0 && axis < rank;
    if (!native) {
        return cpu_fallback::Kernel<"stack", sig::stack>::call(tensors, dim);
    }
    std::vector<int64_t> shape = tensors[0].sizes().vec();
    shape.insert(shape.begin() + axis, static_cast<int64_t>(tensors.size()));
    const int index = index_of(tensors[0].device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    std::vector<Tensor> operands;
    operands.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        operands.push_back(dense(t.dtype() == dtype ? t : cast_on_device(t, dtype)));
    }
    AclArgs args;
    const AclTensorListRef list = args.tensor_list(operands);
    const AclTensorRef outr = args.tensor(out);
    if (scalar_inputs) {
        // AclTensorRef lifts 0-D scalars to 1-D {1}; concatenating along dim 0
        // produces the exact 1-D {N} output expected by stack(0-D tensors, 0).
        cat_api.run(index, list, int64_t{0}, outr);
    } else {
        stack_api.run(index, list, axis, outr);
    }
    return out;
}

// -- cartesian product -------------------------------------------------------

// Every combination of one element from each operand, the first operand
// varying slowest.  Each operand is broadcast into the full grid and the grid
// is read back row-major, one column per operand.
Tensor cartesian_prod_kernel(const std::vector<Tensor>& tensors) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"cartesian_prod", sig::cartesian_prod>::call(tensors);
    };
    if (tensors.empty()) return host();
    if (tensors.size() == 1) {
        const Tensor& only = tensors[0];
        return on_device(only) && only.dim() == 1 && !has_negative_stride(only) ? only : host();
    }
    const DType dtype = tensors[0].dtype();
    std::vector<int64_t> full;
    full.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        if (!on_device(t) || t.dim() != 1 || t.dtype() != dtype || has_negative_stride(t)) {
            return host();
        }
        full.push_back(t.sizes()[0]);
    }
    const int64_t count = static_cast<int64_t>(tensors.size());
    std::vector<Tensor> columns;
    columns.reserve(tensors.size());
    for (int64_t i = 0; i < count; ++i) {
        std::vector<int64_t> view(static_cast<size_t>(count), 1);
        view[static_cast<size_t>(i)] = full[static_cast<size_t>(i)];
        const Tensor column =
            tensors[static_cast<size_t>(i)].reshape(view).expand(full).reshape({-1, 1});
        if (!column.device().is_privateuse1()) return host();
        columns.push_back(column);
    }
    const Tensor out = Tensor::cat(columns, 1);
    return out.device().is_privateuse1() ? out : host();
}

// -- chunk_cat ---------------------------------------------------------------

// Splits every tensor into ``num_chunks`` pieces along ``dim`` and joins the
// pieces along the dimension after it, zero-padding the split axis when the
// piece count does not divide it.
Tensor chunk_cat_kernel(const std::vector<Tensor>& tensors, int64_t dim,
                        int64_t num_chunks) {
    static const OpApi api("aclnnChunkCat");
    bool native = !tensors.empty() && num_chunks >= 1 && api.valid();
    const DType dtype = tensors.empty() ? DType::Float32 : tensors[0].dtype();
    for (const Tensor& t : tensors) {
        native = native && on_device(t) && is_native_float(t.dtype()) &&
                 t.dtype() == dtype && t.dim() >= 1 && t.dim() <= kMaxAclDims &&
                 t.numel() > 0 && !has_negative_stride(t);
    }
    const int64_t rank = tensors.empty() ? 0 : tensors[0].dim();
    bool same_rank = true;
    for (const Tensor& t : tensors) same_rank = same_rank && t.dim() == rank;
    int64_t axis = dim;
    if (dim < 0) {
        if (!same_rank) {
            native = false;
        } else {
            axis = dim + rank;
        }
    }
    // The operator folds every dimension after ``dim`` into one, so only the
    // leading axis has a direct form.
    native = native && axis == 0;
    if (!native) {
        return cpu_fallback::Kernel<"_chunk_cat", sig::_chunk_cat>::call(
            tensors, dim, num_chunks);
    }
    int64_t cols = 0;
    for (const Tensor& t : tensors) {
        const int64_t rows = t.size(0);
        const int64_t piece = (rows + num_chunks - 1) / num_chunks;
        cols += piece * (t.numel() / rows);
    }
    const int index = index_of(tensors[0].device());
    Tensor out = empty_on({num_chunks, cols}, dtype, index);
    if (out.numel() == 0) return out;
    std::vector<Tensor> operands;
    operands.reserve(tensors.size());
    for (const Tensor& t : tensors) operands.push_back(dense(t));
    AclArgs args;
    const AclTensorListRef list = args.tensor_list(operands);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, list, axis, num_chunks, outr);
    return out;
}

// -- fill_diagonal_ ----------------------------------------------------------

Tensor& fill_diagonal__kernel(Tensor& self, const Scalar& fill_value, bool wrap) {
    static const OpApi api("aclnnInplaceFillDiagonal");
    const bool native = on_device(self) && is_native_float(self.dtype()) && self.dim() >= 2 &&
                        self.is_contiguous() && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"fill_diagonal_", sig::fill_diagonal_>::call(
            self, fill_value, wrap);
    }
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    api.run(index_of(self.device()), selfr, args.scalar(fill_value, self.dtype()), wrap);
    return self;
}

// -- layout queries ----------------------------------------------------------

// Every query below answers about the layout the tensor already carries:
// sizes, steps, dtype and the flags beside them.  Nothing is read from the
// device, so routing them through the host path would copy the whole buffer
// to answer a number that is already on hand.

int64_t dim_kernel(const Tensor& self) { return self.dim(); }

int64_t numel_kernel(const Tensor& self) { return self.numel(); }

std::vector<int64_t> size_kernel(const Tensor& self) { return self.sizes().vec(); }

int64_t size_int_kernel(const Tensor& self, int64_t dim) { return self.size(dim); }

std::vector<int64_t> stride_kernel(const Tensor& self) { return self.strides(); }

int64_t stride_int_kernel(const Tensor& self, int64_t dim) { return self.stride(dim); }

bool is_complex_kernel(const Tensor& self) { return isComplexType(self.dtype()); }

bool is_floating_point_kernel(const Tensor& self) { return isFloatingType(self.dtype()); }

bool is_signed_kernel(const Tensor& self) { return isSignedType(self.dtype()); }

bool is_quantized_kernel(const Tensor& self) {
    return self.impl()->has_quantizer() || isQIntType(self.dtype());
}

// No backend in this build distributes a tensor across processes, so the
// answer is the same for every tensor of this device.
bool is_distributed_kernel(const Tensor& self) {
    (void)self;
    return false;
}

bool is_contiguous_kernel(const Tensor& self) { return self.is_contiguous(); }

bool is_contiguous_format_kernel(const Tensor& self, int64_t memory_format) {
    return self.is_contiguous(static_cast<MemoryFormat>(memory_format));
}

// Pinned memory is host memory that stays page-locked; a device buffer is
// never that, whichever device the caller names.
bool is_pinned_kernel(const Tensor& self, std::optional<Device> device) {
    (void)device;
    return self.is_pinned();
}

bool is_coalesced_kernel(const Tensor& self) { return self.is_coalesced(); }

int64_t version_kernel(const Tensor& self) { return static_cast<int64_t>(self._version()); }

// The adjoint of a permutation maps the incoming gradient back through the
// inverse order; the view shares the storage, so no element is moved.
Tensor permute_backward_kernel(const Tensor& grad_output, const Tensor& self,
                               const std::vector<int64_t>& dims) {
    (void)self;
    const int64_t ndim = grad_output.dim();
    TP_CHECK(static_cast<int64_t>(dims.size()) == ndim,
             "permute_backward: dims size mismatch");
    std::vector<int64_t> inverse(static_cast<size_t>(ndim));
    for (int64_t i = 0; i < ndim; ++i) {
        inverse[static_cast<size_t>(wrap_dim(dims[static_cast<size_t>(i)], ndim))] = i;
    }
    return grad_output.permute(inverse);
}

// The axes are reordered in the metadata alone: the result is a view whose
// sizes and strides follow the requested order over the same storage.
Tensor permute_kernel(const Tensor& self, const std::vector<int64_t>& dims) {
    const int64_t ndim = self.dim();
    TP_CHECK(static_cast<int64_t>(dims.size()) == ndim,
             "permute(): number of dimensions in the tensor input does not match the length "
             "of the desired ordering of dimensions");
    std::vector<int64_t> new_sizes(static_cast<size_t>(ndim));
    std::vector<int64_t> new_strides(static_cast<size_t>(ndim));
    std::vector<bool> seen(static_cast<size_t>(ndim), false);
    for (int64_t i = 0; i < ndim; ++i) {
        const int64_t d = wrap_dim(dims[static_cast<size_t>(i)], ndim);
        TP_CHECK(!seen[static_cast<size_t>(d)], "permute(): duplicate dims are not allowed.");
        seen[static_cast<size_t>(d)] = true;
        new_sizes[static_cast<size_t>(i)] = self.size(d);
        new_strides[static_cast<size_t>(i)] = self.stride(d);
    }
    return self.as_strided(new_sizes, new_strides);
}

// -- squeeze/select/slice backward -------------------------------------------

bool native_gradient_operand(const Tensor& t) {
    return on_device(t) && is_native_float(t.dtype()) && t.dim() <= kMaxAclDims &&
           !has_negative_stride(t);
}

// The adjoint of a squeeze is a reshape; the view shares the storage.
Tensor squeeze_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    return grad_output.reshape(self.sizes().vec());
}

// The adjoint of a select places the incoming gradient at the selected index
// and leaves the rest a zero tensor.
Tensor select_backward_kernel(const Tensor& grad_output, const Tensor& self,
                              int64_t dim, int64_t index) {
    auto host = [&] {
        return cpu_fallback::Kernel<"select_backward",
                                    sig::select_backward>::call(grad_output, self, dim, index);
    };
    if (!native_gradient_operand(grad_output)) return host();
    Tensor grad_input = Tensor::zeros(self.sizes().vec(), grad_output.dtype(),
                                      grad_output.device());
    grad_input.select(dim, index).copy_(grad_output);
    return grad_input.device().is_privateuse1() ? grad_input : host();
}

// The adjoint of a slice places the incoming gradient in the sliced range and
// leaves the rest a zero tensor.
Tensor slice_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                             std::optional<int64_t> start, std::optional<int64_t> end,
                             int64_t step) {
    auto host = [&] {
        return cpu_fallback::Kernel<"slice_backward", sig::slice_backward>::call(
            grad_output, self, dim, start, end, step);
    };
    if (!native_gradient_operand(grad_output)) return host();
    Tensor grad_input = Tensor::zeros(self.sizes().vec(), grad_output.dtype(),
                                      grad_output.device());
    grad_input.slice(dim, start.value_or(0),
                     end.value_or(std::numeric_limits<int64_t>::max()), step)
        .copy_(grad_output);
    return grad_input.device().is_privateuse1() ? grad_input : host();
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUShapeKernels) {
    m.impl("expand", static_cast<sig::expand*>(&expand_kernel));
    m.impl("broadcast_to", static_cast<sig::broadcast_to*>(&broadcast_to_kernel));
    m.impl("broadcast_tensors",
           static_cast<sig::broadcast_tensors*>(&broadcast_tensors_kernel));
    m.impl("select_scatter", static_cast<sig::select_scatter*>(&select_scatter_kernel));
    m.impl("slice_scatter", static_cast<sig::slice_scatter*>(&slice_scatter_kernel));
    m.impl("diagonal_scatter", static_cast<sig::diagonal_scatter*>(&diagonal_scatter_kernel));
    m.impl("block_diag", static_cast<sig::block_diag*>(&block_diag_kernel));
    m.impl("vander", static_cast<sig::vander*>(&vander_kernel));
    m.impl("linalg_vander", static_cast<sig::linalg_vander*>(&linalg_vander_kernel));
    m.impl("diagonal", static_cast<sig::diagonal*>(&diagonal_kernel));
    m.impl("linalg_diagonal", static_cast<sig::linalg_diagonal*>(&linalg_diagonal_kernel));
    m.impl("tril", static_cast<sig::tril*>(&tril_kernel));
    m.impl("triu", static_cast<sig::triu*>(&triu_kernel));
    m.impl("roll", static_cast<sig::roll*>(&roll_kernel));
    m.impl("repeat", static_cast<sig::repeat*>(&repeat_kernel));
    m.impl("constant_pad_nd", static_cast<sig::constant_pad_nd*>(&constant_pad_nd_kernel));
    m.impl("constant_pad_nd_backward",
           static_cast<sig::constant_pad_nd_backward*>(&constant_pad_nd_backward_kernel));
    m.impl("replication_pad1d",
           static_cast<sig::replication_pad1d*>(&replication_pad1d_kernel));
    m.impl("replication_pad1d_backward",
           static_cast<sig::replication_pad1d_backward*>(&replication_pad1d_backward_kernel));
    m.impl("replication_pad2d",
           static_cast<sig::replication_pad2d*>(&replication_pad2d_kernel));
    m.impl("replication_pad2d_backward",
           static_cast<sig::replication_pad2d_backward*>(&replication_pad2d_backward_kernel));
    m.impl("replication_pad3d",
           static_cast<sig::replication_pad3d*>(&replication_pad3d_kernel));
    m.impl("replication_pad3d_backward",
           static_cast<sig::replication_pad3d_backward*>(&replication_pad3d_backward_kernel));
    m.impl("reflection_pad1d",
           static_cast<sig::reflection_pad1d*>(&reflection_pad1d_kernel));
    m.impl("reflection_pad1d_backward",
           static_cast<sig::reflection_pad1d_backward*>(&reflection_pad1d_backward_kernel));
    m.impl("reflection_pad2d",
           static_cast<sig::reflection_pad2d*>(&reflection_pad2d_kernel));
    m.impl("reflection_pad2d_backward",
           static_cast<sig::reflection_pad2d_backward*>(&reflection_pad2d_backward_kernel));
    m.impl("reflection_pad3d",
           static_cast<sig::reflection_pad3d*>(&reflection_pad3d_kernel));
    m.impl("reflection_pad3d_backward",
           static_cast<sig::reflection_pad3d_backward*>(&reflection_pad3d_backward_kernel));
    m.impl("replication_pad_nd",
           static_cast<sig::replication_pad_nd*>(&replication_pad_nd_kernel));
    m.impl("replication_pad_nd_backward",
           static_cast<sig::replication_pad_nd_backward*>(
               &replication_pad_nd_backward_kernel));
    m.impl("reflection_pad_nd",
           static_cast<sig::reflection_pad_nd*>(&reflection_pad_nd_kernel));
    m.impl("reflection_pad_nd_backward",
           static_cast<sig::reflection_pad_nd_backward*>(
               &reflection_pad_nd_backward_kernel));
    m.impl("circular_pad_nd", static_cast<sig::circular_pad_nd*>(&circular_pad_nd_kernel));
    m.impl("circular_pad_nd_backward",
           static_cast<sig::circular_pad_nd_backward*>(&circular_pad_nd_backward_kernel));
    m.impl("im2col", static_cast<sig::im2col*>(&im2col_kernel));
    m.impl("im2col_backward",
           static_cast<sig::im2col_backward*>(&im2col_backward_kernel));
    m.impl("diag", static_cast<sig::diag*>(&diag_kernel));
    m.impl("diagflat", static_cast<sig::diagflat*>(&diagflat_kernel));
    m.impl("trace", static_cast<sig::trace*>(&trace_kernel));
    m.impl("diagonal_backward",
           static_cast<sig::diagonal_backward*>(&diagonal_backward_kernel));
    m.impl("trace_backward", static_cast<sig::trace_backward*>(&trace_backward_kernel));
    m.impl("permute", static_cast<sig::permute*>(&permute_kernel));
    m.impl("permute_backward", static_cast<sig::permute_backward*>(&permute_backward_kernel));
    m.impl("squeeze_backward", static_cast<sig::squeeze_backward*>(&squeeze_backward_kernel));
    m.impl("select_backward", static_cast<sig::select_backward*>(&select_backward_kernel));
    m.impl("slice_backward", static_cast<sig::slice_backward*>(&slice_backward_kernel));
    m.impl("diag_embed", static_cast<sig::diag_embed*>(&diag_embed_kernel));
    m.impl("flip", static_cast<sig::flip*>(&flip_kernel));
    m.impl("diff", static_cast<sig::diff*>(&diff_kernel));
    m.impl("rot90", static_cast<sig::rot90*>(&rot90_kernel));
    m.impl("channel_shuffle", static_cast<sig::channel_shuffle*>(&channel_shuffle_kernel));
    m.impl("pixel_shuffle", static_cast<sig::pixel_shuffle*>(&pixel_shuffle_kernel));
    m.impl("pixel_unshuffle", static_cast<sig::pixel_unshuffle*>(&pixel_unshuffle_kernel));
    m.impl("stack", static_cast<sig::stack*>(&stack_kernel));
    m.impl("cartesian_prod", static_cast<sig::cartesian_prod*>(&cartesian_prod_kernel));
    m.impl("_chunk_cat", static_cast<sig::_chunk_cat*>(&chunk_cat_kernel));
    m.impl("tril_", static_cast<sig::tril_*>(&tril__kernel));
    m.impl("triu_", static_cast<sig::triu_*>(&triu__kernel));
    m.impl("fill_diagonal_", static_cast<sig::fill_diagonal_*>(&fill_diagonal__kernel));
    m.impl("col2im", static_cast<sig::col2im*>(&col2im_kernel));
    m.impl("col2im_backward",
           static_cast<sig::col2im_backward*>(&col2im_backward_kernel));
    m.impl("unfold_backward", static_cast<sig::unfold_backward*>(&unfold_backward_kernel));
    m.impl("dim", static_cast<sig::dim*>(&dim_kernel));
    m.impl("numel", static_cast<sig::numel*>(&numel_kernel));
    m.impl("size", static_cast<sig::size*>(&size_kernel));
    m.impl("size.int", static_cast<sig::size__int*>(&size_int_kernel));
    m.impl("stride", static_cast<sig::stride*>(&stride_kernel));
    m.impl("stride.int", static_cast<sig::stride__int*>(&stride_int_kernel));
    m.impl("is_complex", static_cast<sig::is_complex*>(&is_complex_kernel));
    m.impl("is_floating_point",
           static_cast<sig::is_floating_point*>(&is_floating_point_kernel));
    m.impl("is_signed", static_cast<sig::is_signed*>(&is_signed_kernel));
    m.impl("is_quantized", static_cast<sig::is_quantized*>(&is_quantized_kernel));
    m.impl("is_distributed", static_cast<sig::is_distributed*>(&is_distributed_kernel));
    m.impl("is_contiguous", static_cast<sig::is_contiguous*>(&is_contiguous_kernel));
    m.impl("is_contiguous.memory_format",
           static_cast<sig::is_contiguous__memory_format*>(&is_contiguous_format_kernel));
    m.impl("is_pinned", static_cast<sig::is_pinned*>(&is_pinned_kernel));
    m.impl("is_coalesced", static_cast<sig::is_coalesced*>(&is_coalesced_kernel));
    m.impl("_version", static_cast<sig::_version*>(&version_kernel));
}

} // namespace npu
} // namespace tensorplay
