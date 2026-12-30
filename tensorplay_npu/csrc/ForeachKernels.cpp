// The foreach operators: one call applies the same elementwise step to
// every tensor of a list.  Each entry is dispatched like the plain operator,
// so the device body of the step runs per tensor without a host round trip.

#include <string>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "Tensor.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

using TensorList = std::vector<Tensor>;

void check_pair(const TensorList& self, const TensorList& other) {
    TP_CHECK(self.size() == other.size(), "foreach: the lists hold ", self.size(), " and ",
             other.size(), " tensors, which must match");
}

template <typename Fn>
TensorList map_list(const TensorList& self, Fn fn) {
    TensorList out;
    out.reserve(self.size());
    for (const Tensor& t : self) out.push_back(fn(t));
    return out;
}

template <typename Item, typename Fn>
TensorList map_item(const TensorList& self, const Item& item, Fn fn) {
    TensorList out;
    out.reserve(self.size());
    for (const Tensor& t : self) out.push_back(fn(t, item));
    return out;
}

template <typename Fn>
TensorList zip_list(const TensorList& self, const TensorList& other, Fn fn) {
    check_pair(self, other);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(fn(self[i], other[i]));
    return out;
}

template <typename Fn>
void each_inplace(TensorList self, Fn fn) {
    for (Tensor& t : self) fn(t);
}

template <typename Item, typename Fn>
void each_item_inplace(TensorList self, const Item& item, Fn fn) {
    for (Tensor& t : self) fn(t, item);
}

template <typename Fn>
void zip_inplace(TensorList self, const TensorList& other, Fn fn) {
    check_pair(self, other);
    for (size_t i = 0; i < self.size(); ++i) fn(self[i], other[i]);
}

// -- fused list launches -----------------------------------------------------
//
// The toolkit's foreach entry points take the whole list in one launch.  They
// need every entry on the device in one common floating element type without
// negative strides; a list that does not qualify keeps the per-tensor loop.
// The writing forms reuse the reading operator with the operand list as its
// own output. Pass the same ACL descriptor for both roles.

bool fused_list_ok(const TensorList& self) {
    if (self.empty()) return false;
    // A list of one is one ordinary call: the batch entries cost their own
    // tiling and the plain kernel is cheaper, which is what the reference does
    // with the same input.
    if (self.size() == 1) return false;
    const DType dtype = self.front().dtype();
    if (!is_native_float(dtype)) return false;
    for (const Tensor& t : self) {
        if (!t.device().is_privateuse1() || t.dtype() != dtype || t.dim() > kMaxAclDims ||
            t.numel() == 0 || has_negative_stride(t)) {
            return false;
        }
    }
    return true;
}

bool fused_lists_ok(const TensorList& self, const TensorList& other) {
    return fused_list_ok(self) && other.size() == self.size() && fused_list_ok(other) &&
           other.front().dtype() == self.front().dtype();
}

TensorList fresh_results(const TensorList& self) {
    TensorList out;
    out.reserve(self.size());
    for (const Tensor& t : self)
        out.push_back(empty_on(t.sizes().vec(), t.dtype(), index_of(t.device())));
    return out;
}

// CANN aclnnForeach* kernels cap the tensor-list length (e.g. 50 tensors for
// ForeachMulScalarList -> EZ0014 on 62-parameter ResNet-18).  Chunk any larger
// list so every launch stays within [2, kMaxForeachChunk] when total >= 2.
constexpr size_t kMaxForeachChunk = 48;

template <typename Fn>
void run_foreach_chunked(size_t total, Fn fn) {
    size_t offset = 0;
    while (offset < total) {
        const size_t rem = total - offset;
        const size_t step =
            rem <= kMaxForeachChunk
                ? rem
                : (rem - kMaxForeachChunk == 1 ? kMaxForeachChunk - 1 : kMaxForeachChunk);
        fn(offset, step);
        offset += step;
    }
}

template <typename T>
std::vector<T> slice_vec(const std::vector<T>& v, size_t offset, size_t count) {
    return std::vector<T>(v.begin() + static_cast<std::ptrdiff_t>(offset),
                          v.begin() + static_cast<std::ptrdiff_t>(offset + count));
}

// out = api(x)
TensorList fused_unary(const OpApi& api, const TensorList& self) {
    TensorList out = fresh_results(self);
    const int dev = index_of(self.front().device());
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        const TensorList oc = slice_vec(out, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclTensorListRef results = args.tensor_list(oc);
        api.run(dev, xr, results);
    });
    return out;
}

// x = api(x, out=x)
void fused_unary_(const OpApi& api, TensorList self) {
    const int dev = index_of(self.front().device());
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        api.run(dev, xr, xr);
    });
}

// out = api(x, scalar)
TensorList fused_scalar(const OpApi& api, const TensorList& self, const Scalar& value) {
    TensorList out = fresh_results(self);
    const int dev = index_of(self.front().device());
    const DType dt = self.front().dtype();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        const TensorList oc = slice_vec(out, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclScalarRef vr = args.scalar(value, dt);
        const AclTensorListRef results = args.tensor_list(oc);
        api.run(dev, xr, vr, results);
    });
    return out;
}

// x = api(x, scalar, out=x)
void fused_scalar_(const OpApi& api, TensorList self, const Scalar& value) {
    const int dev = index_of(self.front().device());
    const DType dt = self.front().dtype();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclScalarRef vr = args.scalar(value, dt);
        api.run(dev, xr, vr, xr);
    });
}

// out = api(x, scalars)
TensorList fused_scalar_list(const OpApi& api, const TensorList& self,
                             const std::vector<Scalar>& values) {
    TensorList out = fresh_results(self);
    const int dev = index_of(self.front().device());
    const DType dt = self.front().dtype();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        const std::vector<Scalar> vc = slice_vec(values, off, n);
        const TensorList oc = slice_vec(out, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclScalarListRef vr = args.scalar_list(vc, dt);
        const AclTensorListRef results = args.tensor_list(oc);
        api.run(dev, xr, vr, results);
    });
    return out;
}

// x = api(x, scalars, out=x)
void fused_scalar_list_(const OpApi& api, TensorList self, const std::vector<Scalar>& values) {
    const int dev = index_of(self.front().device());
    const DType dt = self.front().dtype();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        const std::vector<Scalar> vc = slice_vec(values, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclScalarListRef vr = args.scalar_list(vc, dt);
        api.run(dev, xr, vr, xr);
    });
}

// out = api(x, other)
TensorList fused_binary(const OpApi& api, const TensorList& self, const TensorList& other) {
    TensorList out = fresh_results(self);
    const int dev = index_of(self.front().device());
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        const TensorList yc = slice_vec(other, off, n);
        const TensorList oc = slice_vec(out, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclTensorListRef yr = args.tensor_list(yc);
        const AclTensorListRef results = args.tensor_list(oc);
        api.run(dev, xr, yr, results);
    });
    return out;
}

// x = api(x, other, out=x)
void fused_binary_(const OpApi& api, TensorList self, const TensorList& other) {
    const int dev = index_of(self.front().device());
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        const TensorList yc = slice_vec(other, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclTensorListRef yr = args.tensor_list(yc);
        api.run(dev, xr, yr, xr);
    });
}

// out = api(x, other, alpha)  -- alpha the scalar form of add/sub/lerp
TensorList fused_binary_scalar(const OpApi& api, const TensorList& self, const TensorList& other,
                               const Scalar& value) {
    TensorList out = fresh_results(self);
    const int dev = index_of(self.front().device());
    const DType dt = self.front().dtype();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        const TensorList yc = slice_vec(other, off, n);
        const TensorList oc = slice_vec(out, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclTensorListRef yr = args.tensor_list(yc);
        const AclScalarRef vr = args.scalar(value, dt);
        const AclTensorListRef results = args.tensor_list(oc);
        api.run(dev, xr, yr, vr, results);
    });
    return out;
}

// x = api(x, other, alpha, out=x)
void fused_binary_scalar_(const OpApi& api, TensorList self, const TensorList& other,
                          const Scalar& value) {
    const int dev = index_of(self.front().device());
    const DType dt = self.front().dtype();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList xc = slice_vec(self, off, n);
        const TensorList yc = slice_vec(other, off, n);
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(xc);
        const AclTensorListRef yr = args.tensor_list(yc);
        const AclScalarRef vr = args.scalar(value, dt);
        api.run(dev, xr, yr, vr, xr);
    });
}

// out = api(x1, x2, x3)
TensorList fused_ternary(const OpApi& api, const TensorList& self, const TensorList& t1,
                         const TensorList& t2) {
    TensorList out = fresh_results(self);
    const int dev = index_of(self.front().device());
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList c1 = slice_vec(self, off, n);
        const TensorList c2 = slice_vec(t1, off, n);
        const TensorList c3 = slice_vec(t2, off, n);
        const TensorList oc = slice_vec(out, off, n);
        AclArgs args;
        const AclTensorListRef x1 = args.tensor_list(c1);
        const AclTensorListRef x2 = args.tensor_list(c2);
        const AclTensorListRef x3 = args.tensor_list(c3);
        const AclTensorListRef results = args.tensor_list(oc);
        api.run(dev, x1, x2, x3, results);
    });
    return out;
}

// x = api(x1, x2, x3, out=x1)
void fused_ternary_(const OpApi& api, TensorList self, const TensorList& t1,
                    const TensorList& t2) {
    const int dev = index_of(self.front().device());
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList c1 = slice_vec(self, off, n);
        const TensorList c2 = slice_vec(t1, off, n);
        const TensorList c3 = slice_vec(t2, off, n);
        AclArgs args;
        const AclTensorListRef x1 = args.tensor_list(c1);
        const AclTensorListRef x2 = args.tensor_list(c2);
        const AclTensorListRef x3 = args.tensor_list(c3);
        api.run(dev, x1, x2, x3, x1);
    });
}

// out = api(x1, x2, x3, scalar)
TensorList fused_ternary_scalar(const OpApi& api, const TensorList& self, const TensorList& t1,
                                const TensorList& t2, const Scalar& value) {
    TensorList out = fresh_results(self);
    const int dev = index_of(self.front().device());
    const DType dt = self.front().dtype();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList c1 = slice_vec(self, off, n);
        const TensorList c2 = slice_vec(t1, off, n);
        const TensorList c3 = slice_vec(t2, off, n);
        const TensorList oc = slice_vec(out, off, n);
        AclArgs args;
        const AclTensorListRef x1 = args.tensor_list(c1);
        const AclTensorListRef x2 = args.tensor_list(c2);
        const AclTensorListRef x3 = args.tensor_list(c3);
        const AclScalarRef vr = args.scalar(value, dt);
        const AclTensorListRef results = args.tensor_list(oc);
        api.run(dev, x1, x2, x3, vr, results);
    });
    return out;
}

// x = api(x1, x2, x3, scalar, out=x1)
void fused_ternary_scalar_(const OpApi& api, TensorList self, const TensorList& t1,
                           const TensorList& t2, const Scalar& value) {
    const int dev = index_of(self.front().device());
    const DType dt = self.front().dtype();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList c1 = slice_vec(self, off, n);
        const TensorList c2 = slice_vec(t1, off, n);
        const TensorList c3 = slice_vec(t2, off, n);
        AclArgs args;
        const AclTensorListRef x1 = args.tensor_list(c1);
        const AclTensorListRef x2 = args.tensor_list(c2);
        const AclTensorListRef x3 = args.tensor_list(c3);
        const AclScalarRef vr = args.scalar(value, dt);
        api.run(dev, x1, x2, x3, vr, x1);
    });
}

// out = api(x1, x2, x3, coefficients)  -- coefficients a device tensor
TensorList fused_ternary_tensor(const OpApi& api, const TensorList& self, const TensorList& t1,
                                const TensorList& t2, const Tensor& coefficients) {
    TensorList out = fresh_results(self);
    const int dev = index_of(self.front().device());
    const bool slice_coeff =
        coefficients.dim() == 1 && static_cast<size_t>(coefficients.size(0)) == self.size();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList c1 = slice_vec(self, off, n);
        const TensorList c2 = slice_vec(t1, off, n);
        const TensorList c3 = slice_vec(t2, off, n);
        const TensorList oc = slice_vec(out, off, n);
        const Tensor coeff =
            slice_coeff ? coefficients.narrow(0, static_cast<int64_t>(off), static_cast<int64_t>(n))
                        : coefficients;
        AclArgs args;
        const AclTensorListRef x1 = args.tensor_list(c1);
        const AclTensorListRef x2 = args.tensor_list(c2);
        const AclTensorListRef x3 = args.tensor_list(c3);
        const AclTensorRef vr = args.tensor(coeff);
        const AclTensorListRef results = args.tensor_list(oc);
        api.run(dev, x1, x2, x3, vr, results);
    });
    return out;
}

// x = api(x1, x2, x3, coefficients, out=x1)
void fused_ternary_tensor_(const OpApi& api, TensorList self, const TensorList& t1,
                           const TensorList& t2, const Tensor& coefficients) {
    const int dev = index_of(self.front().device());
    const bool slice_coeff =
        coefficients.dim() == 1 && static_cast<size_t>(coefficients.size(0)) == self.size();
    run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
        const TensorList c1 = slice_vec(self, off, n);
        const TensorList c2 = slice_vec(t1, off, n);
        const TensorList c3 = slice_vec(t2, off, n);
        const Tensor coeff =
            slice_coeff ? coefficients.narrow(0, static_cast<int64_t>(off), static_cast<int64_t>(n))
                        : coefficients;
        AclArgs args;
        const AclTensorListRef x1 = args.tensor_list(c1);
        const AclTensorListRef x2 = args.tensor_list(c2);
        const AclTensorListRef x3 = args.tensor_list(c3);
        const AclTensorRef vr = args.tensor(coeff);
        api.run(dev, x1, x2, x3, vr, x1);
    });
}

// -- mixed-precision non-finite check and unscale -----------------------------

// One launch scans every gradient, raises the shared flag when any of them
// holds an infinity or a NaN, and otherwise multiplies it by ``inv_scale``.
// Tensors that carry a non-finite value are left as they are.  The whole list
// has to live on the device with one common element type; the operator keeps
// the buffers and writes back into them.
void amp_non_finite_check_and_unscale(TensorList self, Tensor& found_inf,
                                      const Tensor& inv_scale) {
    static const OpApi api("aclnnForeachNonFiniteCheckAndUnscale");
    bool native = api.valid() && !self.empty() && self.size() <= 256 &&
                  found_inf.defined() && inv_scale.defined() &&
                  found_inf.device().is_privateuse1() &&
                  inv_scale.device().is_privateuse1() &&
                  found_inf.dtype() == DType::Float32 &&
                  inv_scale.dtype() == DType::Float32 &&
                  found_inf.numel() == 1 && inv_scale.numel() == 1;
    if (native) {
        const DType dtype = self.front().dtype();
        for (const Tensor& grad : self) {
            if (!grad.device().is_privateuse1() || grad.dtype() != dtype ||
                !is_native_float(dtype) || grad.dim() > kMaxAclDims ||
                has_negative_stride(grad)) {
                native = false;
                break;
            }
        }
    }
    if (!native) {
        cpu_fallback::Kernel<"_amp_foreach_non_finite_check_and_unscale_",
                             sig::_amp_foreach_non_finite_check_and_unscale_>::call(
            self, found_inf, inv_scale);
        return;
    }
    const int index = index_of(found_inf.device());
    AclArgs args;
    // The operator's list element views read the caller's buffers directly; it
    // makes its own packed copies where needed and views the results back.
    const AclTensorListRef grads = args.tensor_list(self);
    const AclTensorRef fr = args.tensor(found_inf);
    const AclTensorRef sr = args.tensor(inv_scale);
    api.run(index, grads, fr, sr);
}

// -- add ---------------------------------------------------------------------

TensorList foreach_add_scalar(const TensorList& self, const Scalar& scalar) {
    // The constant-list spelling of the same broadcast is the cheaper one:
    // on a three-element list it measured 24.6us against 43.1us for the
    // scalar entry, and it is the same kernel underneath.
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachAddScalarList");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, values);
    return map_list(self, [&](const Tensor& t) { return t.add(scalar); });
}

void foreach_add_scalar_(TensorList self, const Scalar& scalar) {
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachAddScalarList");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, values);
        return;
    }
    each_inplace(self, [&](Tensor& t) { t.add_(scalar); });
}

TensorList foreach_add_list(const TensorList& self, const TensorList& other,
                            const Scalar& alpha) {
    static const OpApi api("aclnnForeachAddListV2");
    if (fused_lists_ok(self, other) && api.valid()) {
        return fused_binary_scalar(api, self, other, alpha);
    }
    return zip_list(self, other,
                    [&](const Tensor& a, const Tensor& b) { return a.add(b, alpha); });
}

void foreach_add_list_(TensorList self, const TensorList& other, const Scalar& alpha) {
    static const OpApi api("aclnnForeachAddListV2");
    if (fused_lists_ok(self, other) && api.valid()) {
        fused_binary_scalar_(api, self, other, alpha);
        return;
    }
    zip_inplace(self, other, [&](Tensor& a, const Tensor& b) { a.add_(b, alpha); });
}

TensorList foreach_add_scalar_list(const TensorList& self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachAddScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, scalars);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].add(scalars[i]));
    return out;
}

void foreach_add_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachAddScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, scalars);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].add_(scalars[i]);
}

TensorList foreach_add_tensor(const TensorList& self, const Tensor& other,
                              const Scalar& alpha) {
    return map_item(self, other, [&](const Tensor& t, const Tensor& o) { return t.add(o, alpha); });
}

void foreach_add_tensor_(TensorList self, const Tensor& other, const Scalar& alpha) {
    each_item_inplace(self, other, [&](Tensor& t, const Tensor& o) { t.add_(o, alpha); });
}

// -- sub ---------------------------------------------------------------------

TensorList foreach_sub_scalar(const TensorList& self, const Scalar& scalar) {
    // The constant-list spelling of the same broadcast is the cheaper one:
    // on a three-element list it measured 24.6us against 43.1us for the
    // scalar entry, and it is the same kernel underneath.
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachSubScalarList");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, values);
    return map_list(self, [&](const Tensor& t) { return t.sub(scalar); });
}

void foreach_sub_scalar_(TensorList self, const Scalar& scalar) {
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachSubScalarList");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, values);
        return;
    }
    each_inplace(self, [&](Tensor& t) { t.sub_(scalar); });
}

TensorList foreach_sub_list(const TensorList& self, const TensorList& other,
                            const Scalar& alpha) {
    static const OpApi api("aclnnForeachSubListV2");
    if (fused_lists_ok(self, other) && api.valid()) {
        return fused_binary_scalar(api, self, other, alpha);
    }
    return zip_list(self, other,
                    [&](const Tensor& a, const Tensor& b) { return a.sub(b, alpha); });
}

void foreach_sub_list_(TensorList self, const TensorList& other, const Scalar& alpha) {
    static const OpApi api("aclnnForeachSubListV2");
    if (fused_lists_ok(self, other) && api.valid()) {
        fused_binary_scalar_(api, self, other, alpha);
        return;
    }
    zip_inplace(self, other, [&](Tensor& a, const Tensor& b) { a.sub_(b, alpha); });
}

TensorList foreach_sub_scalar_list(const TensorList& self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachSubScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, scalars);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].sub(scalars[i]));
    return out;
}

void foreach_sub_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachSubScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, scalars);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].sub_(scalars[i]);
}

TensorList foreach_sub_tensor(const TensorList& self, const Tensor& other,
                              const Scalar& alpha) {
    return map_item(self, other, [&](const Tensor& t, const Tensor& o) { return t.sub(o, alpha); });
}

void foreach_sub_tensor_(TensorList self, const Tensor& other, const Scalar& alpha) {
    each_item_inplace(self, other, [&](Tensor& t, const Tensor& o) { t.sub_(o, alpha); });
}

// -- mul ---------------------------------------------------------------------

TensorList foreach_mul_scalar(const TensorList& self, const Scalar& scalar) {
    // The constant-list spelling of the same broadcast is the cheaper one:
    // on a three-element list it measured 24.6us against 43.1us for the
    // scalar entry, and it is the same kernel underneath.
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachMulScalarList");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, values);
    return map_list(self, [&](const Tensor& t) { return t.mul(scalar); });
}

void foreach_mul_scalar_(TensorList self, const Scalar& scalar) {
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachMulScalarList");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, values);
        return;
    }
    each_inplace(self, [&](Tensor& t) { t.mul_(scalar); });
}

TensorList foreach_mul_list(const TensorList& self, const TensorList& other) {
    static const OpApi api("aclnnForeachMulList");
    if (fused_lists_ok(self, other) && api.valid()) return fused_binary(api, self, other);
    return zip_list(self, other, [](const Tensor& a, const Tensor& b) { return a.mul(b); });
}

void foreach_mul_list_(TensorList self, const TensorList& other) {
    static const OpApi api("aclnnForeachMulList");
    if (fused_lists_ok(self, other) && api.valid()) {
        fused_binary_(api, self, other);
        return;
    }
    zip_inplace(self, other, [](Tensor& a, const Tensor& b) { a.mul_(b); });
}

TensorList foreach_mul_scalar_list(const TensorList& self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachMulScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, scalars);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].mul(scalars[i]));
    return out;
}

void foreach_mul_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachMulScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, scalars);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].mul_(scalars[i]);
}

TensorList foreach_mul_tensor(const TensorList& self, const Tensor& other) {
    static const OpApi api("aclnnForeachMulScalar");
    if (fused_list_ok(self) && other.device().is_privateuse1() &&
        index_of(other.device()) == index_of(self.front().device()) &&
        other.numel() == 1 && is_native_float(other.dtype()) && api.valid()) {
        const int dev = index_of(self.front().device());
        const DType dt = self.front().dtype();
        Tensor s = other.dtype() == dt ? other : cast_on_device(other, dt);
        if (!s.is_contiguous()) s = contiguous_on_device(s);
        Tensor s1d = s.dim() == 1 ? s : s.reshape({1});
        TensorList out = fresh_results(self);
        run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
            const TensorList xc = slice_vec(self, off, n);
            const TensorList oc = slice_vec(out, off, n);
            AclArgs args;
            api.run(dev, args.tensor_list(xc), args.tensor(s1d), args.tensor_list(oc));
        });
        return out;
    }
    return map_item(self, other, [](const Tensor& t, const Tensor& o) { return t.mul(o); });
}

void foreach_mul_tensor_(TensorList self, const Tensor& other) {
    static const OpApi api("aclnnForeachMulScalar");
    if (fused_list_ok(self) && other.device().is_privateuse1() &&
        index_of(other.device()) == index_of(self.front().device()) &&
        other.numel() == 1 && is_native_float(other.dtype()) && api.valid()) {
        const int dev = index_of(self.front().device());
        const DType dt = self.front().dtype();
        Tensor s = other.dtype() == dt ? other : cast_on_device(other, dt);
        if (!s.is_contiguous()) s = contiguous_on_device(s);
        Tensor s1d = s.dim() == 1 ? s : s.reshape({1});
        run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
            const TensorList xc = slice_vec(self, off, n);
            AclArgs args;
            const AclTensorListRef xr = args.tensor_list(xc);
            api.run(dev, xr, args.tensor(s1d), xr);
        });
        return;
    }
    each_item_inplace(self, other, [](Tensor& t, const Tensor& o) { t.mul_(o); });
}

// -- div ---------------------------------------------------------------------

TensorList foreach_div_scalar(const TensorList& self, const Scalar& scalar) {
    // The constant-list spelling of the same broadcast is the cheaper one:
    // on a three-element list it measured 24.6us against 43.1us for the
    // scalar entry, and it is the same kernel underneath.
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachDivScalarList");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, values);
    return map_list(self, [&](const Tensor& t) { return t.div(scalar); });
}

void foreach_div_scalar_(TensorList self, const Scalar& scalar) {
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachDivScalarList");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, values);
        return;
    }
    each_inplace(self, [&](Tensor& t) { t.div_(scalar); });
}

TensorList foreach_div_list(const TensorList& self, const TensorList& other) {
    static const OpApi api("aclnnForeachDivList");
    if (fused_lists_ok(self, other) && api.valid()) return fused_binary(api, self, other);
    return zip_list(self, other, [](const Tensor& a, const Tensor& b) { return a.div(b); });
}

void foreach_div_list_(TensorList self, const TensorList& other) {
    static const OpApi api("aclnnForeachDivList");
    if (fused_lists_ok(self, other) && api.valid()) {
        fused_binary_(api, self, other);
        return;
    }
    zip_inplace(self, other, [](Tensor& a, const Tensor& b) { a.div_(b); });
}

TensorList foreach_div_scalar_list(const TensorList& self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachDivScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, scalars);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].div(scalars[i]));
    return out;
}

void foreach_div_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachDivScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, scalars);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].div_(scalars[i]);
}

TensorList foreach_div_tensor(const TensorList& self, const Tensor& other) {
    return map_item(self, other, [](const Tensor& t, const Tensor& o) { return t.div(o); });
}

void foreach_div_tensor_(TensorList self, const Tensor& other) {
    each_item_inplace(self, other, [](Tensor& t, const Tensor& o) { t.div_(o); });
}

// -- addcmul / addcdiv -------------------------------------------------------

// The packed form carries one constant per list entry; the values are read
// once and the passes below then take the scalar form.
std::vector<Scalar> unpack_scalars(const Tensor& scalars, size_t count) {
    TP_CHECK(scalars.dim() == 1 && scalars.size(0) == static_cast<int64_t>(count),
             "foreach: the packed constants must hold one entry per list element");
    std::vector<Scalar> values;
    values.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        values.push_back(scalars.select(0, static_cast<int64_t>(i)).item());
    }
    return values;
}

TensorList foreach_addcmul_scalar(const TensorList& self, const TensorList& tensor1,
                                  const TensorList& tensor2, const Scalar& value) {
    static const OpApi api("aclnnForeachAddcmulScalarV2");
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    if (fused_lists_ok(self, tensor1) && fused_lists_ok(self, tensor2) && api.valid()) {
        return fused_ternary_scalar(api, self, tensor1, tensor2, value);
    }
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].addcmul(tensor1[i], tensor2[i], value));
    return out;
}

void foreach_addcmul_scalar_(TensorList self, const TensorList& tensor1,
                             const TensorList& tensor2, const Scalar& value) {
    static const OpApi api("aclnnForeachAddcmulScalarV2");
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    if (fused_lists_ok(self, tensor1) && fused_lists_ok(self, tensor2) && api.valid()) {
        fused_ternary_scalar_(api, self, tensor1, tensor2, value);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].addcmul_(tensor1[i], tensor2[i], value);
}

TensorList foreach_addcmul_scalar_list(const TensorList& self, const TensorList& tensor1,
                                       const TensorList& tensor2,
                                       const std::vector<Scalar>& scalars) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].addcmul(tensor1[i], tensor2[i], scalars[i]));
    return out;
}

void foreach_addcmul_scalar_list_(TensorList self, const TensorList& tensor1,
                                  const TensorList& tensor2, const std::vector<Scalar>& scalars) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i)
        self[i].addcmul_(tensor1[i], tensor2[i], scalars[i]);
}

TensorList foreach_addcmul_tensor(const TensorList& self, const TensorList& tensor1,
                                  const TensorList& tensor2, const Tensor& scalars) {
    static const OpApi api("aclnnForeachAddcmulList");
    const bool fused = fused_lists_ok(self, tensor1) && fused_lists_ok(self, tensor2) &&
                       scalars.device().is_privateuse1() && scalars.numel() > 0 &&
                       is_native_float(scalars.dtype()) && !has_negative_stride(scalars) &&
                       api.valid();
    if (fused) return fused_ternary_tensor(api, self, tensor1, tensor2, scalars);
    return foreach_addcmul_scalar_list(self, tensor1, tensor2,
                                       unpack_scalars(scalars, self.size()));
}

void foreach_addcmul_tensor_(TensorList self, const TensorList& tensor1,
                             const TensorList& tensor2, const Tensor& scalars) {
    static const OpApi api("aclnnForeachAddcmulList");
    const bool fused = fused_lists_ok(self, tensor1) && fused_lists_ok(self, tensor2) &&
                       scalars.device().is_privateuse1() && scalars.numel() > 0 &&
                       is_native_float(scalars.dtype()) && !has_negative_stride(scalars) &&
                       api.valid();
    if (fused) {
        fused_ternary_tensor_(api, self, tensor1, tensor2, scalars);
        return;
    }
    foreach_addcmul_scalar_list_(self, tensor1, tensor2, unpack_scalars(scalars, self.size()));
}

TensorList foreach_addcdiv_scalar(const TensorList& self, const TensorList& tensor1,
                                  const TensorList& tensor2, const Scalar& value) {
    static const OpApi api("aclnnForeachAddcdivScalarV2");
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    if (fused_lists_ok(self, tensor1) && fused_lists_ok(self, tensor2) && api.valid()) {
        return fused_ternary_scalar(api, self, tensor1, tensor2, value);
    }
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].addcdiv(tensor1[i], tensor2[i], value));
    return out;
}

void foreach_addcdiv_scalar_(TensorList self, const TensorList& tensor1,
                             const TensorList& tensor2, const Scalar& value) {
    static const OpApi api("aclnnForeachAddcdivScalarV2");
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    if (fused_lists_ok(self, tensor1) && fused_lists_ok(self, tensor2) && api.valid()) {
        fused_ternary_scalar_(api, self, tensor1, tensor2, value);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].addcdiv_(tensor1[i], tensor2[i], value);
}

TensorList foreach_addcdiv_scalar_list(const TensorList& self, const TensorList& tensor1,
                                       const TensorList& tensor2,
                                       const std::vector<Scalar>& scalars) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].addcdiv(tensor1[i], tensor2[i], scalars[i]));
    return out;
}

void foreach_addcdiv_scalar_list_(TensorList self, const TensorList& tensor1,
                                  const TensorList& tensor2, const std::vector<Scalar>& scalars) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i)
        self[i].addcdiv_(tensor1[i], tensor2[i], scalars[i]);
}

TensorList foreach_addcdiv_tensor(const TensorList& self, const TensorList& tensor1,
                                  const TensorList& tensor2, const Tensor& scalars) {
    static const OpApi api("aclnnForeachAddcdivList");
    const bool fused = fused_lists_ok(self, tensor1) && fused_lists_ok(self, tensor2) &&
                       scalars.device().is_privateuse1() && scalars.numel() > 0 &&
                       is_native_float(scalars.dtype()) && !has_negative_stride(scalars) &&
                       api.valid();
    if (fused) return fused_ternary_tensor(api, self, tensor1, tensor2, scalars);
    return foreach_addcdiv_scalar_list(self, tensor1, tensor2,
                                       unpack_scalars(scalars, self.size()));
}

void foreach_addcdiv_tensor_(TensorList self, const TensorList& tensor1,
                             const TensorList& tensor2, const Tensor& scalars) {
    static const OpApi api("aclnnForeachAddcdivList");
    const bool fused = fused_lists_ok(self, tensor1) && fused_lists_ok(self, tensor2) &&
                       scalars.device().is_privateuse1() && scalars.numel() > 0 &&
                       is_native_float(scalars.dtype()) && !has_negative_stride(scalars) &&
                       api.valid();
    if (fused) {
        fused_ternary_tensor_(api, self, tensor1, tensor2, scalars);
        return;
    }
    foreach_addcdiv_scalar_list_(self, tensor1, tensor2, unpack_scalars(scalars, self.size()));
}

// -- unary -------------------------------------------------------------------

TensorList foreach_sqrt(const TensorList& self) {
    static const OpApi api("aclnnForeachSqrt");
    if (fused_list_ok(self) && api.valid()) return fused_unary(api, self);
    return map_list(self, [](const Tensor& t) { return t.sqrt(); });
}

void foreach_sqrt_(TensorList self) {
    static const OpApi api("aclnnForeachSqrt");
    if (fused_list_ok(self) && api.valid()) {
        fused_unary_(api, self);
        return;
    }
    each_inplace(self, [](Tensor& t) { t.sqrt_(); });
}

TensorList foreach_neg(const TensorList& self) {
    static const OpApi api("aclnnForeachNeg");
    if (fused_list_ok(self) && api.valid()) return fused_unary(api, self);
    return map_list(self, [](const Tensor& t) { return t.neg(); });
}

void foreach_neg_(TensorList self) {
    static const OpApi api("aclnnForeachNeg");
    if (fused_list_ok(self) && api.valid()) {
        fused_unary_(api, self);
        return;
    }
    each_inplace(self, [](Tensor& t) { t.neg_(); });
}

void foreach_zero_(TensorList self) {
    static const OpApi api("aclnnForeachZeroInplace");
    if (fused_list_ok(self) && api.valid()) {
        const int dev = index_of(self.front().device());
        run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
            const TensorList xc = slice_vec(self, off, n);
            AclArgs args;
            const AclTensorListRef xr = args.tensor_list(xc);
            api.run(dev, xr);
        });
        return;
    }
    each_inplace(self, [](Tensor& t) { t.zero_(); });
}

// -- the unary group ---------------------------------------------------------

#define TP_FOREACH_UNARY(name, API)                                               \
    TensorList foreach_##name(const TensorList& self) {                            \
        static const OpApi api(API);                                               \
        if (fused_list_ok(self) && api.valid()) return fused_unary(api, self);     \
        return map_list(self, [](const Tensor& t) { return t.name(); });           \
    }                                                                              \
    void foreach_##name##_(TensorList self) {                                      \
        static const OpApi api(API);                                               \
        if (fused_list_ok(self) && api.valid()) {                                  \
            fused_unary_(api, self);                                               \
            return;                                                                \
        }                                                                          \
        each_inplace(self, [](Tensor& t) { t.name##_(); });                        \
    }

TP_FOREACH_UNARY(abs, "aclnnForeachAbs")
TP_FOREACH_UNARY(acos, "aclnnForeachAcos")
TP_FOREACH_UNARY(asin, "aclnnForeachAsin")
TP_FOREACH_UNARY(atan, "aclnnForeachAtan")
TP_FOREACH_UNARY(ceil, "")
TP_FOREACH_UNARY(cos, "aclnnForeachCos")
TP_FOREACH_UNARY(cosh, "aclnnForeachCosh")
TP_FOREACH_UNARY(erf, "aclnnForeachErf")
TP_FOREACH_UNARY(erfc, "aclnnForeachErfc")
TP_FOREACH_UNARY(exp, "aclnnForeachExp")
TP_FOREACH_UNARY(expm1, "aclnnForeachExpm1")
TP_FOREACH_UNARY(floor, "")
TP_FOREACH_UNARY(frac, "")
TP_FOREACH_UNARY(lgamma, "")
TP_FOREACH_UNARY(log, "aclnnForeachLog")
TP_FOREACH_UNARY(log1p, "aclnnForeachLog1p")
TP_FOREACH_UNARY(log10, "aclnnForeachLog10")
TP_FOREACH_UNARY(log2, "aclnnForeachLog2")
TP_FOREACH_UNARY(reciprocal, "aclnnForeachReciprocal")
TP_FOREACH_UNARY(round, "")
TP_FOREACH_UNARY(rsqrt, "")
TP_FOREACH_UNARY(sigmoid, "aclnnForeachSigmoid")
TP_FOREACH_UNARY(sign, "aclnnForeachSign")
TP_FOREACH_UNARY(sin, "aclnnForeachSin")
TP_FOREACH_UNARY(sinh, "aclnnForeachSinh")
TP_FOREACH_UNARY(tan, "aclnnForeachTan")
TP_FOREACH_UNARY(tanh, "aclnnForeachTanh")
TP_FOREACH_UNARY(trunc, "")

#undef TP_FOREACH_UNARY

// -- maximum / minimum -------------------------------------------------------

TensorList foreach_maximum_scalar(const TensorList& self, const Scalar& scalar) {
    // The constant-list spelling of the same broadcast is the cheaper one:
    // on a three-element list it measured 24.6us against 43.1us for the
    // scalar entry, and it is the same kernel underneath.
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachMaximumScalarList");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, values);
    return map_list(self, [&](const Tensor& t) { return t.clamp_min(scalar); });
}

void foreach_maximum_scalar_(TensorList self, const Scalar& scalar) {
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachMaximumScalarList");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, values);
        return;
    }
    each_inplace(self, [&](Tensor& t) { t.clamp_min_(scalar); });
}

TensorList foreach_minimum_scalar(const TensorList& self, const Scalar& scalar) {
    // The constant-list spelling of the same broadcast is the cheaper one:
    // on a three-element list it measured 24.6us against 43.1us for the
    // scalar entry, and it is the same kernel underneath.
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachMinimumScalarList");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, values);
    return map_list(self, [&](const Tensor& t) { return t.clamp_max(scalar); });
}

void foreach_minimum_scalar_(TensorList self, const Scalar& scalar) {
    const std::vector<Scalar> values(self.size(), scalar);
    static const OpApi api("aclnnForeachMinimumScalarList");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, values);
        return;
    }
    each_inplace(self, [&](Tensor& t) { t.clamp_max_(scalar); });
}

TensorList foreach_maximum_list(const TensorList& self, const TensorList& other) {
    static const OpApi api("aclnnForeachMaximumList");
    if (fused_lists_ok(self, other) && api.valid()) return fused_binary(api, self, other);
    return zip_list(self, other, [](const Tensor& a, const Tensor& b) { return a.maximum(b); });
}

void foreach_maximum_list_(TensorList self, const TensorList& other) {
    static const OpApi api("aclnnForeachMaximumList");
    if (fused_lists_ok(self, other) && api.valid()) {
        fused_binary_(api, self, other);
        return;
    }
    zip_inplace(self, other, [](Tensor& a, const Tensor& b) { a.copy_(a.maximum(b)); });
}

TensorList foreach_minimum_list(const TensorList& self, const TensorList& other) {
    static const OpApi api("aclnnForeachMinimumList");
    if (fused_lists_ok(self, other) && api.valid()) return fused_binary(api, self, other);
    return zip_list(self, other, [](const Tensor& a, const Tensor& b) { return a.minimum(b); });
}

void foreach_minimum_list_(TensorList self, const TensorList& other) {
    static const OpApi api("aclnnForeachMinimumList");
    if (fused_lists_ok(self, other) && api.valid()) {
        fused_binary_(api, self, other);
        return;
    }
    zip_inplace(self, other, [](Tensor& a, const Tensor& b) { a.copy_(a.minimum(b)); });
}

TensorList foreach_maximum_scalar_list(const TensorList& self,
                                       const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachMaximumScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, scalars);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].clamp_min(scalars[i]));
    return out;
}

void foreach_maximum_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachMaximumScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, scalars);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].clamp_min_(scalars[i]);
}

TensorList foreach_minimum_scalar_list(const TensorList& self,
                                       const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachMinimumScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, scalars);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].clamp_max(scalars[i]));
    return out;
}

void foreach_minimum_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    static const OpApi api("aclnnForeachMinimumScalarList");
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, scalars);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].clamp_max_(scalars[i]);
}

// The clamp spellings are the deprecated names of the elementwise minimum
// and maximum; ``clamp_min`` bounds below, so it is the maximum.
TensorList foreach_clamp_min_scalar(const TensorList& self, const Scalar& scalar) {
    return foreach_maximum_scalar(self, scalar);
}

void foreach_clamp_min_scalar_(TensorList self, const Scalar& scalar) {
    foreach_maximum_scalar_(self, scalar);
}

TensorList foreach_clamp_max_scalar(const TensorList& self, const Scalar& scalar) {
    return foreach_minimum_scalar(self, scalar);
}

void foreach_clamp_max_scalar_(TensorList self, const Scalar& scalar) {
    foreach_minimum_scalar_(self, scalar);
}

TensorList foreach_clamp_min_list(const TensorList& self, const TensorList& other) {
    return foreach_maximum_list(self, other);
}

void foreach_clamp_min_list_(TensorList self, const TensorList& other) {
    foreach_maximum_list_(self, other);
}

TensorList foreach_clamp_max_list(const TensorList& self, const TensorList& other) {
    return foreach_minimum_list(self, other);
}

void foreach_clamp_max_list_(TensorList self, const TensorList& other) {
    foreach_minimum_list_(self, other);
}

TensorList foreach_clamp_min_scalar_list(const TensorList& self,
                                         const std::vector<Scalar>& scalars) {
    return foreach_maximum_scalar_list(self, scalars);
}

void foreach_clamp_min_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    foreach_maximum_scalar_list_(self, scalars);
}

TensorList foreach_clamp_max_scalar_list(const TensorList& self,
                                         const std::vector<Scalar>& scalars) {
    return foreach_minimum_scalar_list(self, scalars);
}

void foreach_clamp_max_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    foreach_minimum_scalar_list_(self, scalars);
}

// -- pow ---------------------------------------------------------------------

TensorList foreach_pow_scalar(const TensorList& self, const Scalar& exponent) {
    static const OpApi api("aclnnForeachPowScalarV2");
    if (fused_list_ok(self) && api.valid()) return fused_scalar(api, self, exponent);
    return map_list(self, [&](const Tensor& t) { return t.pow(exponent); });
}

void foreach_pow_scalar_(TensorList self, const Scalar& exponent) {
    static const OpApi api("aclnnForeachPowScalarV2");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_(api, self, exponent);
        return;
    }
    each_inplace(self, [&](Tensor& t) { t.pow_(exponent); });
}

TensorList foreach_pow_list(const TensorList& self, const TensorList& exponent) {
    static const OpApi api("aclnnForeachPowList");
    if (fused_lists_ok(self, exponent) && api.valid()) return fused_binary(api, self, exponent);
    return zip_list(self, exponent,
                    [](const Tensor& a, const Tensor& b) { return a.pow(b); });
}

void foreach_pow_list_(TensorList self, const TensorList& exponent) {
    static const OpApi api("aclnnForeachPowList");
    if (fused_lists_ok(self, exponent) && api.valid()) {
        fused_binary_(api, self, exponent);
        return;
    }
    zip_inplace(self, exponent, [](Tensor& a, const Tensor& b) { a.pow_(b); });
}

TensorList foreach_pow_scalar_list(const TensorList& self, const std::vector<Scalar>& exponents) {
    static const OpApi api("aclnnForeachPowScalarList");
    TP_CHECK(self.size() == exponents.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) return fused_scalar_list(api, self, exponents);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].pow(exponents[i]));
    return out;
}

void foreach_pow_scalar_list_(TensorList self, const std::vector<Scalar>& exponents) {
    static const OpApi api("aclnnForeachPowScalarList");
    TP_CHECK(self.size() == exponents.size(), "foreach: the list and the constants must match");
    if (fused_list_ok(self) && api.valid()) {
        fused_scalar_list_(api, self, exponents);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].pow_(exponents[i]);
}

// One scalar base raised to a list of exponents: the fused form takes the
// base as a constant and the exponents as the list.
TensorList foreach_pow_scalar_tensor(const Scalar& self, const TensorList& exponent) {
    static const OpApi api("aclnnForeachPowScalarAndTensor");
    if (fused_list_ok(exponent) && api.valid()) {
        TensorList out = fresh_results(exponent);
        const int dev = index_of(exponent.front().device());
        const DType dt = exponent.front().dtype();
        run_foreach_chunked(exponent.size(), [&](size_t off, size_t n) {
            const TensorList xc = slice_vec(exponent, off, n);
            const TensorList oc = slice_vec(out, off, n);
            AclArgs args;
            const AclScalarRef vr = args.scalar(self, dt);
            const AclTensorListRef xr = args.tensor_list(xc);
            const AclTensorListRef results = args.tensor_list(oc);
            api.run(dev, vr, xr, results);
        });
        return out;
    }
    return map_list(exponent, [&](const Tensor& value) {
        Tensor base = Tensor::full({}, self, value.dtype(), value.device());
        return base.pow(value);
    });
}

// -- lerp ---------------------------------------------------------------------

TensorList foreach_lerp_scalar(const TensorList& self, const TensorList& tensors1,
                               const Scalar& weight) {
    static const OpApi api("aclnnForeachLerpScalar");
    check_pair(self, tensors1);
    if (fused_lists_ok(self, tensors1) && api.valid()) {
        return fused_binary_scalar(api, self, tensors1, weight);
    }
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].lerp(tensors1[i], weight));
    return out;
}

void foreach_lerp_scalar_(TensorList self, const TensorList& tensors1, const Scalar& weight) {
    static const OpApi api("aclnnForeachLerpScalar");
    check_pair(self, tensors1);
    if (fused_lists_ok(self, tensors1) && api.valid()) {
        fused_binary_scalar_(api, self, tensors1, weight);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].lerp_(tensors1[i], weight);
}

TensorList foreach_lerp_list(const TensorList& self, const TensorList& tensors1,
                             const TensorList& weights) {
    static const OpApi api("aclnnForeachLerpList");
    check_pair(self, tensors1);
    check_pair(self, weights);
    if (fused_lists_ok(self, tensors1) && fused_lists_ok(self, weights) && api.valid()) {
        return fused_ternary(api, self, tensors1, weights);
    }
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].lerp(tensors1[i], weights[i]));
    return out;
}

void foreach_lerp_list_(TensorList self, const TensorList& tensors1, const TensorList& weights) {
    static const OpApi api("aclnnForeachLerpList");
    check_pair(self, tensors1);
    check_pair(self, weights);
    if (fused_lists_ok(self, tensors1) && fused_lists_ok(self, weights) && api.valid()) {
        fused_ternary_(api, self, tensors1, weights);
        return;
    }
    for (size_t i = 0; i < self.size(); ++i) self[i].lerp_(tensors1[i], weights[i]);
}

TensorList foreach_lerp_scalar_list(const TensorList& self, const TensorList& tensors1,
                                    const std::vector<Scalar>& weights) {
    check_pair(self, tensors1);
    TP_CHECK(self.size() == weights.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].lerp(tensors1[i], weights[i]));
    return out;
}

void foreach_lerp_scalar_list_(TensorList self, const TensorList& tensors1,
                               const std::vector<Scalar>& weights) {
    check_pair(self, tensors1);
    TP_CHECK(self.size() == weights.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i) self[i].lerp_(tensors1[i], weights[i]);
}

// -- norm / powsum ------------------------------------------------------------

// Both reductions collapse every axis to one value per tensor: the norm is
// ``(sum |x|^ord)^(1/ord)``, its plain power sum drops the root.
TensorList foreach_norm_scalar(const TensorList& self, const Scalar& ord,
                               std::optional<DType> dtype) {
    static const OpApi api("aclnnForeachNorm");
    const double order = ord.isComplex() ? 0.0 : ord.to<double>();
    // The portable ACLNN fast path supports L1 and L2 norms.
    constexpr size_t max_fused_tensors = 24;
    if ((order == 1.0 || order == 2.0) && self.size() <= max_fused_tensors &&
        fused_list_ok(self) && api.valid() &&
        (!dtype.has_value() || dtype.value() == DType::Undefined ||
         dtype.value() == self.front().dtype())) {
        const int index = index_of(self.front().device());
        TensorList out;
        out.reserve(self.size());
        for (const Tensor& t : self) out.push_back(empty_on({}, t.dtype(), index));
        AclArgs args;
        const AclTensorListRef xr = args.tensor_list(self);
        const AclScalarRef vr = args.scalar(ord, DType::Float32);
        const AclTensorListRef results = args.tensor_list(out);
        api.run(index, xr, vr, results);
        return out;
    }
    TensorList out;
    out.reserve(self.size());
    for (const Tensor& t : self)
        out.push_back(Tensor::linalg_vector_norm(t, ord, std::nullopt, false, dtype));
    return out;
}

TensorList foreach_powsum_scalar(const TensorList& self, const Scalar& ord,
                                 std::optional<DType> dtype) {
    const DType accumulate = dtype.value_or(DType::Undefined);
    TensorList out;
    out.reserve(self.size());
    for (const Tensor& t : self) out.push_back(t.abs().pow(ord).sum(accumulate));
    return out;
}

// -- mm -----------------------------------------------------------------------

TensorList foreach_mm(const TensorList& self, const TensorList& mat2) {
    check_pair(self, mat2);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].mm(mat2[i]));
    return out;
}

// Each tensor collapses to its largest element.
TensorList foreach_max(const TensorList& self) {
    TensorList out;
    out.reserve(self.size());
    for (const Tensor& t : self) out.push_back(t.max());
    return out;
}

// -- copies between the entries of two lists ----------------------------------

// Each destination keeps its own shape and element type, so the copy casts
// the source value into the destination descriptor rather than replacing it.
void foreach_copy_(TensorList self, const TensorList& src, bool non_blocking) {
    // The toolkit's fused copy takes the whole list in one launch (the
    // runtime's batched memcpy only does H2D/D2H, not D2D).  Lists it would
    // refuse keep the per-tensor loop.
    static const OpApi api("aclnnForeachCopy");
    if (fused_lists_ok(self, src) && api.valid()) {
        const int dev = index_of(self.front().device());
        run_foreach_chunked(self.size(), [&](size_t off, size_t n) {
            const TensorList sc = slice_vec(src, off, n);
            const TensorList dc = slice_vec(self, off, n);
            AclArgs args;
            const AclTensorListRef sr = args.tensor_list(sc);
            const AclTensorListRef dr = args.tensor_list(dc);
            api.run(dev, sr, dr);
        });
        return;
    }
    zip_inplace(std::move(self), src, [&](Tensor& dst, const Tensor& s) {
        dst.copy_(s, non_blocking);
    });
}

// The owning form reports the sources themselves; the destination list only
// fixes how many results there are.
TensorList foreach_copy(const TensorList& self, const TensorList& src, bool non_blocking) {
    (void)non_blocking;
    check_pair(self, src);
    return map_list(src, [](const Tensor& s) { return s.clone(); });
}

// A fresh tensor per entry, on the entry's own device and in its own type.
TensorList foreach_clone(const TensorList& self, std::optional<int64_t> memory_format) {
    return map_list(self, [&](const Tensor& t) { return t.clone(memory_format); });
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUForeachKernels) {
    m.impl("_amp_foreach_non_finite_check_and_unscale_",
           static_cast<sig::_amp_foreach_non_finite_check_and_unscale_*>(
               &amp_non_finite_check_and_unscale));
    m.impl("_foreach_add.Scalar", static_cast<sig::_foreach_add__Scalar*>(&foreach_add_scalar));
    m.impl("_foreach_add_.Scalar",
           static_cast<sig::_foreach_add___Scalar*>(&foreach_add_scalar_));
    m.impl("_foreach_add.List", static_cast<sig::_foreach_add__List*>(&foreach_add_list));
    m.impl("_foreach_add_.List", static_cast<sig::_foreach_add___List*>(&foreach_add_list_));
    m.impl("_foreach_add.ScalarList",
           static_cast<sig::_foreach_add__ScalarList*>(&foreach_add_scalar_list));
    m.impl("_foreach_add_.ScalarList",
           static_cast<sig::_foreach_add___ScalarList*>(&foreach_add_scalar_list_));
    m.impl("_foreach_add.Tensor", static_cast<sig::_foreach_add__Tensor*>(&foreach_add_tensor));
    m.impl("_foreach_add_.Tensor",
           static_cast<sig::_foreach_add___Tensor*>(&foreach_add_tensor_));

    m.impl("_foreach_sub.Scalar", static_cast<sig::_foreach_sub__Scalar*>(&foreach_sub_scalar));
    m.impl("_foreach_sub_.Scalar",
           static_cast<sig::_foreach_sub___Scalar*>(&foreach_sub_scalar_));
    m.impl("_foreach_sub.List", static_cast<sig::_foreach_sub__List*>(&foreach_sub_list));
    m.impl("_foreach_sub_.List", static_cast<sig::_foreach_sub___List*>(&foreach_sub_list_));
    m.impl("_foreach_sub.ScalarList",
           static_cast<sig::_foreach_sub__ScalarList*>(&foreach_sub_scalar_list));
    m.impl("_foreach_sub_.ScalarList",
           static_cast<sig::_foreach_sub___ScalarList*>(&foreach_sub_scalar_list_));
    m.impl("_foreach_sub.Tensor", static_cast<sig::_foreach_sub__Tensor*>(&foreach_sub_tensor));
    m.impl("_foreach_sub_.Tensor",
           static_cast<sig::_foreach_sub___Tensor*>(&foreach_sub_tensor_));

    m.impl("_foreach_mul.Scalar", static_cast<sig::_foreach_mul__Scalar*>(&foreach_mul_scalar));
    m.impl("_foreach_mul_.Scalar",
           static_cast<sig::_foreach_mul___Scalar*>(&foreach_mul_scalar_));
    m.impl("_foreach_mul.List", static_cast<sig::_foreach_mul__List*>(&foreach_mul_list));
    m.impl("_foreach_mul_.List", static_cast<sig::_foreach_mul___List*>(&foreach_mul_list_));
    m.impl("_foreach_mul.ScalarList",
           static_cast<sig::_foreach_mul__ScalarList*>(&foreach_mul_scalar_list));
    m.impl("_foreach_mul_.ScalarList",
           static_cast<sig::_foreach_mul___ScalarList*>(&foreach_mul_scalar_list_));
    m.impl("_foreach_mul.Tensor", static_cast<sig::_foreach_mul__Tensor*>(&foreach_mul_tensor));
    m.impl("_foreach_mul_.Tensor",
           static_cast<sig::_foreach_mul___Tensor*>(&foreach_mul_tensor_));

    m.impl("_foreach_div.Scalar", static_cast<sig::_foreach_div__Scalar*>(&foreach_div_scalar));
    m.impl("_foreach_div_.Scalar",
           static_cast<sig::_foreach_div___Scalar*>(&foreach_div_scalar_));
    m.impl("_foreach_div.List", static_cast<sig::_foreach_div__List*>(&foreach_div_list));
    m.impl("_foreach_div_.List", static_cast<sig::_foreach_div___List*>(&foreach_div_list_));
    m.impl("_foreach_div.ScalarList",
           static_cast<sig::_foreach_div__ScalarList*>(&foreach_div_scalar_list));
    m.impl("_foreach_div_.ScalarList",
           static_cast<sig::_foreach_div___ScalarList*>(&foreach_div_scalar_list_));
    m.impl("_foreach_div.Tensor", static_cast<sig::_foreach_div__Tensor*>(&foreach_div_tensor));
    m.impl("_foreach_div_.Tensor",
           static_cast<sig::_foreach_div___Tensor*>(&foreach_div_tensor_));

    m.impl("_foreach_addcmul.Scalar",
           static_cast<sig::_foreach_addcmul__Scalar*>(&foreach_addcmul_scalar));
    m.impl("_foreach_addcmul_.Scalar",
           static_cast<sig::_foreach_addcmul___Scalar*>(&foreach_addcmul_scalar_));
    m.impl("_foreach_addcmul.ScalarList",
           static_cast<sig::_foreach_addcmul__ScalarList*>(&foreach_addcmul_scalar_list));
    m.impl("_foreach_addcmul_.ScalarList",
           static_cast<sig::_foreach_addcmul___ScalarList*>(&foreach_addcmul_scalar_list_));
    m.impl("_foreach_addcmul.Tensor",
           static_cast<sig::_foreach_addcmul__Tensor*>(&foreach_addcmul_tensor));
    m.impl("_foreach_addcmul_.Tensor",
           static_cast<sig::_foreach_addcmul___Tensor*>(&foreach_addcmul_tensor_));

    m.impl("_foreach_addcdiv.Scalar",
           static_cast<sig::_foreach_addcdiv__Scalar*>(&foreach_addcdiv_scalar));
    m.impl("_foreach_addcdiv_.Scalar",
           static_cast<sig::_foreach_addcdiv___Scalar*>(&foreach_addcdiv_scalar_));
    m.impl("_foreach_addcdiv.ScalarList",
           static_cast<sig::_foreach_addcdiv__ScalarList*>(&foreach_addcdiv_scalar_list));
    m.impl("_foreach_addcdiv_.ScalarList",
           static_cast<sig::_foreach_addcdiv___ScalarList*>(&foreach_addcdiv_scalar_list_));
    m.impl("_foreach_addcdiv.Tensor",
           static_cast<sig::_foreach_addcdiv__Tensor*>(&foreach_addcdiv_tensor));
    m.impl("_foreach_addcdiv_.Tensor",
           static_cast<sig::_foreach_addcdiv___Tensor*>(&foreach_addcdiv_tensor_));

    m.impl("_foreach_sqrt", static_cast<sig::_foreach_sqrt*>(&foreach_sqrt));
    m.impl("_foreach_sqrt_", static_cast<sig::_foreach_sqrt_*>(&foreach_sqrt_));
    m.impl("_foreach_neg", static_cast<sig::_foreach_neg*>(&foreach_neg));
    m.impl("_foreach_neg_", static_cast<sig::_foreach_neg_*>(&foreach_neg_));
    m.impl("_foreach_zero_", static_cast<sig::_foreach_zero_*>(&foreach_zero_));
    m.impl("_foreach_copy", static_cast<sig::_foreach_copy*>(&foreach_copy));
    m.impl("_foreach_copy_", static_cast<sig::_foreach_copy_*>(&foreach_copy_));
    m.impl("_foreach_clone", static_cast<sig::_foreach_clone*>(&foreach_clone));
#define TP_FOREACH_UNARY_IMPL(name)                                                 \
    m.impl("_foreach_" #name, static_cast<sig::_foreach_##name*>(&foreach_##name));   \
    m.impl("_foreach_" #name "_",                                                    \
           static_cast<sig::_foreach_##name##_*>(&foreach_##name##_));

    TP_FOREACH_UNARY_IMPL(abs)
    TP_FOREACH_UNARY_IMPL(acos)
    TP_FOREACH_UNARY_IMPL(asin)
    TP_FOREACH_UNARY_IMPL(atan)
    TP_FOREACH_UNARY_IMPL(ceil)
    TP_FOREACH_UNARY_IMPL(cos)
    TP_FOREACH_UNARY_IMPL(cosh)
    TP_FOREACH_UNARY_IMPL(erf)
    TP_FOREACH_UNARY_IMPL(erfc)
    TP_FOREACH_UNARY_IMPL(exp)
    TP_FOREACH_UNARY_IMPL(expm1)
    TP_FOREACH_UNARY_IMPL(floor)
    TP_FOREACH_UNARY_IMPL(frac)
    TP_FOREACH_UNARY_IMPL(lgamma)
    TP_FOREACH_UNARY_IMPL(log)
    TP_FOREACH_UNARY_IMPL(log1p)
    TP_FOREACH_UNARY_IMPL(log10)
    TP_FOREACH_UNARY_IMPL(log2)
    TP_FOREACH_UNARY_IMPL(reciprocal)
    TP_FOREACH_UNARY_IMPL(round)
    TP_FOREACH_UNARY_IMPL(rsqrt)
    TP_FOREACH_UNARY_IMPL(sigmoid)
    TP_FOREACH_UNARY_IMPL(sign)
    TP_FOREACH_UNARY_IMPL(sin)
    TP_FOREACH_UNARY_IMPL(sinh)
    TP_FOREACH_UNARY_IMPL(tan)
    TP_FOREACH_UNARY_IMPL(tanh)
    TP_FOREACH_UNARY_IMPL(trunc)

#undef TP_FOREACH_UNARY_IMPL

    m.impl("_foreach_clamp_min.Scalar",
           static_cast<sig::_foreach_clamp_min__Scalar*>(&foreach_clamp_min_scalar));
    m.impl("_foreach_clamp_min_.Scalar",
           static_cast<sig::_foreach_clamp_min___Scalar*>(&foreach_clamp_min_scalar_));
    m.impl("_foreach_clamp_max.Scalar",
           static_cast<sig::_foreach_clamp_max__Scalar*>(&foreach_clamp_max_scalar));
    m.impl("_foreach_clamp_max_.Scalar",
           static_cast<sig::_foreach_clamp_max___Scalar*>(&foreach_clamp_max_scalar_));
    m.impl("_foreach_clamp_min.List",
           static_cast<sig::_foreach_clamp_min__List*>(&foreach_clamp_min_list));
    m.impl("_foreach_clamp_min_.List",
           static_cast<sig::_foreach_clamp_min___List*>(&foreach_clamp_min_list_));
    m.impl("_foreach_clamp_max.List",
           static_cast<sig::_foreach_clamp_max__List*>(&foreach_clamp_max_list));
    m.impl("_foreach_clamp_max_.List",
           static_cast<sig::_foreach_clamp_max___List*>(&foreach_clamp_max_list_));
    m.impl("_foreach_clamp_min.ScalarList",
           static_cast<sig::_foreach_clamp_min__ScalarList*>(&foreach_clamp_min_scalar_list));
    m.impl("_foreach_clamp_min_.ScalarList",
           static_cast<sig::_foreach_clamp_min___ScalarList*>(&foreach_clamp_min_scalar_list_));
    m.impl("_foreach_clamp_max.ScalarList",
           static_cast<sig::_foreach_clamp_max__ScalarList*>(&foreach_clamp_max_scalar_list));
    m.impl("_foreach_clamp_max_.ScalarList",
           static_cast<sig::_foreach_clamp_max___ScalarList*>(&foreach_clamp_max_scalar_list_));


    m.impl("_foreach_maximum.Scalar",
           static_cast<sig::_foreach_maximum__Scalar*>(&foreach_maximum_scalar));
    m.impl("_foreach_maximum_.Scalar",
           static_cast<sig::_foreach_maximum___Scalar*>(&foreach_maximum_scalar_));
    m.impl("_foreach_maximum.List",
           static_cast<sig::_foreach_maximum__List*>(&foreach_maximum_list));
    m.impl("_foreach_maximum_.List",
           static_cast<sig::_foreach_maximum___List*>(&foreach_maximum_list_));
    m.impl("_foreach_maximum.ScalarList",
           static_cast<sig::_foreach_maximum__ScalarList*>(&foreach_maximum_scalar_list));
    m.impl("_foreach_maximum_.ScalarList",
           static_cast<sig::_foreach_maximum___ScalarList*>(&foreach_maximum_scalar_list_));

    m.impl("_foreach_minimum.Scalar",
           static_cast<sig::_foreach_minimum__Scalar*>(&foreach_minimum_scalar));
    m.impl("_foreach_minimum_.Scalar",
           static_cast<sig::_foreach_minimum___Scalar*>(&foreach_minimum_scalar_));
    m.impl("_foreach_minimum.List",
           static_cast<sig::_foreach_minimum__List*>(&foreach_minimum_list));
    m.impl("_foreach_minimum_.List",
           static_cast<sig::_foreach_minimum___List*>(&foreach_minimum_list_));
    m.impl("_foreach_minimum.ScalarList",
           static_cast<sig::_foreach_minimum__ScalarList*>(&foreach_minimum_scalar_list));
    m.impl("_foreach_minimum_.ScalarList",
           static_cast<sig::_foreach_minimum___ScalarList*>(&foreach_minimum_scalar_list_));

    m.impl("_foreach_pow.Scalar", static_cast<sig::_foreach_pow__Scalar*>(&foreach_pow_scalar));
    m.impl("_foreach_pow_.Scalar",
           static_cast<sig::_foreach_pow___Scalar*>(&foreach_pow_scalar_));
    m.impl("_foreach_pow.List", static_cast<sig::_foreach_pow__List*>(&foreach_pow_list));
    m.impl("_foreach_pow_.List", static_cast<sig::_foreach_pow___List*>(&foreach_pow_list_));
    m.impl("_foreach_pow.ScalarList",
           static_cast<sig::_foreach_pow__ScalarList*>(&foreach_pow_scalar_list));
    m.impl("_foreach_pow_.ScalarList",
           static_cast<sig::_foreach_pow___ScalarList*>(&foreach_pow_scalar_list_));
    m.impl("_foreach_pow.ScalarAndTensor",
           static_cast<sig::_foreach_pow__ScalarAndTensor*>(&foreach_pow_scalar_tensor));

    m.impl("_foreach_lerp.Scalar", static_cast<sig::_foreach_lerp__Scalar*>(&foreach_lerp_scalar));
    m.impl("_foreach_lerp_.Scalar",
           static_cast<sig::_foreach_lerp___Scalar*>(&foreach_lerp_scalar_));
    m.impl("_foreach_lerp.List", static_cast<sig::_foreach_lerp__List*>(&foreach_lerp_list));
    m.impl("_foreach_lerp_.List",
           static_cast<sig::_foreach_lerp___List*>(&foreach_lerp_list_));
    m.impl("_foreach_lerp.ScalarList",
           static_cast<sig::_foreach_lerp__ScalarList*>(&foreach_lerp_scalar_list));
    m.impl("_foreach_lerp_.ScalarList",
           static_cast<sig::_foreach_lerp___ScalarList*>(&foreach_lerp_scalar_list_));

    m.impl("_foreach_norm.Scalar",
           static_cast<sig::_foreach_norm__Scalar*>(&foreach_norm_scalar));
    m.impl("_foreach_powsum.Scalar",
           static_cast<sig::_foreach_powsum__Scalar*>(&foreach_powsum_scalar));
    m.impl("_foreach_mm", static_cast<sig::_foreach_mm*>(&foreach_mm));
    m.impl("_foreach_max", static_cast<sig::_foreach_max*>(&foreach_max));
}

} // namespace npu
} // namespace tensorplay
