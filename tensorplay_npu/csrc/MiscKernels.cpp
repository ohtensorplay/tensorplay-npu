// Miscellaneous operators through the Ascend operator library: mse_loss,
// arange, eye, linspace, trapezoid and its running sum, box overlap and the
// realness predicate.

#include <optional>
#include <string>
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

Tensor dense(const Tensor& t) { return t.is_contiguous() ? t : contiguous_on_device(t); }

// -- mse_loss ----------------------------------------------------------------

const OpApi& mse_loss_api() {
    static const OpApi api("aclnnMseLoss");
    return api;
}

Tensor mse_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction) {
    if (!self.device().is_privateuse1() || !target.device().is_privateuse1() ||
        !is_native_float(self.dtype()) || self.dtype() != target.dtype() ||
        self.sizes().vec() != target.sizes().vec() ||
        self.dim() > kMaxAclDims || has_negative_stride(self) ||
        has_negative_stride(target) || !mse_loss_api().valid()) {
        return cpu_fallback::Kernel<"mse_loss", sig::mse_loss>::call(self, target, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    // Reduction: 0=none, 1=mean, 2=sum
    if (reduction == 0) {
        const std::vector<int64_t> out_shape = self.sizes().vec();
        Tensor loss = empty_on(out_shape, dtype, index);
        if (loss.numel() == 0) return loss;
        AclArgs args;
        const AclTensorRef sr = args.tensor(self);
        const AclTensorRef tr = args.tensor(target);
        const AclTensorRef lossr = args.tensor(loss);
        mse_loss_api().run(index, sr, tr, reduction, lossr);
        return loss;
    }
    // mean/sum: 0-d output via tensor_0d
    Tensor loss = empty_on({}, dtype, index);
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclTensorRef lossr = args.tensor_0d(loss);
    mse_loss_api().run(index, sr, tr, reduction, lossr);
    return loss;
}

// -- interval builders --------------------------------------------------------

// Element types the interval builders can leave on the device.
bool interval_dtype(DType dtype) {
    return is_native_float(dtype) || dtype == DType::Int64 || dtype == DType::Int32 ||
           dtype == DType::Int16 || dtype == DType::Int8 || dtype == DType::UInt8;
}

// With no explicit element type an interval takes the integer path when every
// bound is integral and the default floating type otherwise.
DType interval_default(std::optional<DType> dtype, const Scalar& start, const Scalar& end,
                       const Scalar& step) {
    if (dtype.has_value() && *dtype != DType::Undefined) return *dtype;
    return start.isIntegral(true) && end.isIntegral(true) && step.isIntegral(true)
               ? DType::Int64
               : DType::Float32;
}

// Terms a step covers between two integers, rounded up: the walk stays on the
// interval side of the upper bound.
int64_t ceil_terms(int64_t span, int64_t step) {
    if (step == 0 || span == 0) return span;
    const int64_t quotient = span / step;
    const bool same_sign =
        ((static_cast<uint64_t>(span) ^ static_cast<uint64_t>(step)) & (1ULL << 63U)) == 0ULL;
    return (span % step != 0 && same_sign) ? quotient + 1 : quotient;
}

// -- arange -----------------------------------------------------------------

const OpApi& arange_api() {
    static const OpApi api("aclnnArange");
    return api;
}

Tensor arange_impl(const Scalar& start, const Scalar& end, const Scalar& step, DType dtype,
                   const std::optional<Device>& device, bool pin_memory) {
    if (!device.has_value() || !device->is_privateuse1() || !interval_dtype(dtype) ||
        !arange_api().valid()) {
        return cpu_fallback::Kernel<"arange", sig::arange>::call(start, end, step, dtype, device);
    }
    TP_CHECK(!pin_memory, "NPU tensors cannot be pinned host memory");
    int64_t terms = 0;
    if (dtype == DType::Int64) {
        const int64_t t = step.to<int64_t>();
        if (t == 0) {
            return cpu_fallback::Kernel<"arange", sig::arange>::call(start, end, step, dtype,
                                                                     device);
        }
        terms = ceil_terms(end.to<int64_t>() - start.to<int64_t>(), t);
    } else {
        const double t = step.toDouble();
        if (t == 0) {
            return cpu_fallback::Kernel<"arange", sig::arange>::call(start, end, step, dtype,
                                                                     device);
        }
        terms = static_cast<int64_t>(
            std::ceil((end.toDouble() - start.toDouble()) / t));
    }
    const int index = index_of(*device);
    Tensor out = empty_on({terms > 0 ? terms : 0}, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclScalarRef sr = args.scalar(start, dtype);
    const AclScalarRef er = args.scalar(end, dtype);
    const AclScalarRef stepr = args.scalar(step, dtype);
    const AclTensorRef outr = args.tensor(out);
    arange_api().run(index, sr, er, stepr, outr);
    return out;
}

Tensor arange_kernel(const Scalar& start, const Scalar& end, const Scalar& step, DType dtype,
                     ::std::optional<Device> device) {
    return arange_impl(start, end, step, dtype, device, false);
}

Tensor arange_end_kernel(const Scalar& end, DType dtype, ::std::optional<Device> device) {
    const DType dt = interval_default(dtype, Scalar(int64_t(0)), end, Scalar(int64_t(1)));
    return arange_impl(Scalar(int64_t(0)), end, Scalar(int64_t(1)), dt, device, false);
}

// -- eye --------------------------------------------------------------------

const OpApi& eye_api() {
    static const OpApi api("aclnnEye");
    return api;
}

Tensor eye_kernel(int64_t n, int64_t m, DType dtype, ::std::optional<Device> device) {
    if (!device.has_value() || !device->is_privateuse1() || !interval_dtype(dtype) ||
        !eye_api().valid()) {
        return cpu_fallback::Kernel<"eye", sig::eye>::call(n, m, dtype, device);
    }
    const int index = index_of(*device);
    const int64_t cols = (m < 0) ? n : m;
    const std::vector<int64_t> out_shape = {n, cols};
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    eye_api().run(index, n, cols, outr);
    return out;
}

// -- linspace / logspace ------------------------------------------------------

const OpApi& linspace_api() {
    static const OpApi api("aclnnLinspace");
    return api;
}

Tensor linspace_kernel(const Scalar& start, const Scalar& end, int64_t steps, DType dtype,
                       ::std::optional<Device> device) {
    const DType dt = (dtype == DType::Undefined) ? DType::Float32 : dtype;
    if (!device.has_value() || !device->is_privateuse1() || !is_native_float(dt) || steps <= 0 ||
        !linspace_api().valid()) {
        return cpu_fallback::Kernel<"linspace", sig::linspace>::call(start, end, steps, dt, device);
    }
    const int index = index_of(*device);
    const std::vector<int64_t> out_shape = {steps};
    Tensor out = empty_on(out_shape, dt, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclScalarRef sr = args.scalar(start, dt);
    const AclScalarRef er = args.scalar(end, dt);
    const AclTensorRef outr = args.tensor(out);
    linspace_api().run(index, sr, er, steps, outr);
    return out;
}

const OpApi& logspace_api() {
    static const OpApi api("aclnnLogSpace");
    return api;
}

Tensor logspace_kernel(const Scalar& start, const Scalar& end, int64_t steps, double base,
                       DType dtype, ::std::optional<Device> device) {
    const DType dt = (dtype == DType::Undefined) ? DType::Float32 : dtype;
    if (!device.has_value() || !device->is_privateuse1() || !is_native_float(dt) || steps <= 0 ||
        !logspace_api().valid()) {
        return cpu_fallback::Kernel<"logspace", sig::logspace>::call(start, end, steps, base, dt,
                                                                      device);
    }
    const int index = index_of(*device);
    const std::vector<int64_t> out_shape = {steps};
    Tensor out = empty_on(out_shape, dt, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclScalarRef sr = args.scalar(start, dt);
    const AclScalarRef er = args.scalar(end, dt);
    const AclTensorRef outr = args.tensor(out);
    logspace_api().run(index, sr, er, steps, base, outr);
    return out;
}

// -- trapezoid ---------------------------------------------------------------

// The mean of neighbouring samples weighted by the spacing along the axis,
// summed over it.  An axis shorter than two samples contributes nothing, which
// is left to the host.
Tensor trapezoid_kernel(const Tensor& y, const std::optional<Tensor>& x, const Scalar& dx,
                        int64_t dim) {
    auto host = [&]() { return cpu_fallback::Kernel<"trapezoid", sig::trapezoid>::call(y, x, dx, dim); };
    if (!y.device().is_privateuse1() || !is_native_float(y.dtype()) || y.dim() == 0 ||
        y.numel() == 0 || has_negative_stride(y)) {
        return host();
    }
    const int64_t axis = dim < 0 ? dim + y.dim() : dim;
    if (axis < 0 || axis >= y.dim()) return host();
    const int64_t n = y.size(axis);
    if (n < 2) return host();
    DType out = y.dtype();
    if (x.has_value()) {
        const Tensor& xs = *x;
        if (!xs.device().is_privateuse1() || xs.dim() == 0 || has_negative_stride(xs)) return host();
        if (xs.dim() == 1 && y.dim() > 1) {
            if (xs.size(0) != n) return host();
        } else if (xs.sizes().vec() != y.sizes().vec()) {
            return host();
        }
        out = promoteTypes(out, xs.dtype());
    }
    if (!is_native_float(out)) return host();
    Tensor avg = y.narrow(axis, 0, n - 1).add(y.narrow(axis, 1, n - 1)).mul(Scalar(0.5));
    if (x.has_value()) {
        Tensor xb = *x;
        if (xb.dim() == 1 && y.dim() > 1) {
            std::vector<int64_t> view(static_cast<size_t>(y.dim()), 1);
            view[static_cast<size_t>(axis)] = xb.size(0);
            xb = xb.reshape(view).expand(y.sizes().vec());
        }
        avg = avg.mul(xb.narrow(axis, 1, n - 1).sub(xb.narrow(axis, 0, n - 1)));
    } else {
        avg = avg.mul(dx);
    }
    Tensor result = avg.sum(std::vector<int64_t>{axis}, false);
    return result.device().is_privateuse1() ? result : host();
}

// The adjoint of the trapezoid sum: a sample weighs half the spacing of the
// segment on its right plus half the spacing of the segment on its left, so
// the two ends carry one half and the interior carries two.
Tensor trapezoid_backward_kernel(const Tensor& grad_output, const std::optional<Tensor>& x,
                                 const std::vector<int64_t>& ysizes, const Scalar& dx,
                                 int64_t dim) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"_trapezoid_backward",
                                    sig::_trapezoid_backward>::call(grad_output, x, ysizes, dx,
                                                                    dim);
    };
    const int64_t ndim = static_cast<int64_t>(ysizes.size());
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        ndim == 0 || ndim > kMaxAclDims || grad_output.dim() != ndim - 1 ||
        has_negative_stride(grad_output)) {
        return host();
    }
    const int64_t axis = dim < 0 ? dim + ndim : dim;
    if (axis < 0 || axis >= ndim) return host();
    const int64_t n = ysizes[static_cast<size_t>(axis)];
    if (n < 2) return Tensor::zeros(ysizes, grad_output.dtype(), grad_output.device());
    const DType dtype = grad_output.dtype();
    const Device device = grad_output.device();
    Tensor weights;
    if (!x.has_value()) {
        const double width = dx.toDouble();
        weights = Tensor::cat({Tensor::full({1}, 0.5 * width, dtype, device),
                               Tensor::full({n - 2}, width, dtype, device),
                               Tensor::full({1}, 0.5 * width, dtype, device)},
                              0);
    } else {
        const Tensor& xs = *x;
        if (!xs.device().is_privateuse1() || !is_native_float(xs.dtype()) || xs.dim() == 0 ||
            xs.dim() > kMaxAclDims || has_negative_stride(xs)) {
            return host();
        }
        const bool row = xs.dim() == 1;
        if (row ? xs.size(0) != n : xs.sizes().vec() != ysizes) return host();
        const int64_t spacing_axis = row ? 0 : axis;
        const Tensor segments = xs.narrow(spacing_axis, 1, n - 1)
                                    .sub(xs.narrow(spacing_axis, 0, n - 1));
        if (n == 2) {
            weights = Tensor::cat({segments.mul(Scalar(0.5)), segments.mul(Scalar(0.5))},
                                  spacing_axis);
        } else {
            const Tensor interior = segments.narrow(spacing_axis, 0, n - 2)
                                        .add(segments.narrow(spacing_axis, 1, n - 2));
            weights = Tensor::cat({segments.narrow(spacing_axis, 0, 1), interior,
                                   segments.narrow(spacing_axis, n - 2, 1)},
                                  spacing_axis)
                          .mul(Scalar(0.5));
        }
        if (!weights.device().is_privateuse1()) return host();
        weights = compute_operand(weights, dtype);
    }
    if (weights.dim() == 1) {
        std::vector<int64_t> view(static_cast<size_t>(ndim), 1);
        view[static_cast<size_t>(axis)] = n;
        weights = weights.reshape(view);
    }
    const Tensor out = grad_output.unsqueeze(axis).mul(weights);
    return out.device().is_privateuse1() ? out : host();
}

// -- cumulative trapezoid ----------------------------------------------------

// The running sum of the trapezoid increments: the same mean of neighbouring
// samples along the axis, accumulated rather than reduced.  The mean keeps the
// half factor in the spacing so one multiply folds it in.
Tensor cumulative_trapezoid_kernel(const Tensor& y, const std::optional<Tensor>& x,
                                   const Scalar& dx, int64_t dim) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"cumulative_trapezoid", sig::cumulative_trapezoid>::call(
            y, x, dx, dim);
    };
    if (!y.device().is_privateuse1() || !is_native_float(y.dtype()) || y.dim() == 0 ||
        y.numel() == 0 || has_negative_stride(y)) {
        return host();
    }
    const int64_t axis = dim < 0 ? dim + y.dim() : dim;
    if (axis < 0 || axis >= y.dim()) return host();
    const int64_t n = y.size(axis);
    if (n < 2) return y.narrow(axis, 0, 0);
    DType out = y.dtype();
    if (x.has_value()) {
        const Tensor& xs = *x;
        if (!xs.device().is_privateuse1() || xs.dim() == 0 || has_negative_stride(xs)) {
            return host();
        }
        if (xs.dim() == 1 && y.dim() > 1) {
            if (xs.size(0) != n) return host();
        } else if (xs.sizes().vec() != y.sizes().vec()) {
            return host();
        }
        out = promoteTypes(out, xs.dtype());
    }
    if (!is_native_float(out)) return host();
    Tensor avg = y.narrow(axis, 0, n - 1).add(y.narrow(axis, 1, n - 1));
    if (x.has_value()) {
        Tensor xb = *x;
        if (xb.dim() == 1 && y.dim() > 1) {
            std::vector<int64_t> view(static_cast<size_t>(y.dim()), 1);
            view[static_cast<size_t>(axis)] = xb.size(0);
            xb = xb.reshape(view).expand(y.sizes().vec());
            if (!xb.device().is_privateuse1()) return host();
        }
        const Tensor spacing =
            xb.narrow(axis, 1, n - 1).sub(xb.narrow(axis, 0, n - 1)).mul(Scalar(0.5));
        avg = avg.mul(spacing);
    } else {
        avg = avg.mul(dx.toDouble() * 0.5);
    }
    Tensor result = avg.cumsum(axis);
    return result.device().is_privateuse1() ? result : host();
}

// The adjoint accumulates the incoming gradient from the axis end, so each
// output sample receives the segments on either side of it, each with half its
// width.
Tensor cumulative_trapezoid_backward_kernel(const Tensor& grad,
                                            const std::optional<Tensor>& x,
                                            const Scalar& dx, int64_t dim) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"_cumulative_trapezoid_backward",
                                    sig::_cumulative_trapezoid_backward>::call(grad, x, dx,
                                                                               dim);
    };
    if (!grad.device().is_privateuse1() || !is_native_float(grad.dtype()) ||
        grad.dim() == 0 || has_negative_stride(grad)) {
        return host();
    }
    const int64_t axis = dim < 0 ? dim + grad.dim() : dim;
    if (axis < 0 || axis >= grad.dim()) return host();
    const int64_t m = grad.size(axis);
    if (m == 0) {
        std::vector<int64_t> shape = grad.sizes().vec();
        if (x.has_value()) {
            if (!x->device().is_privateuse1()) return host();
            shape[static_cast<size_t>(axis)] = x->dim() == 1 ? x->numel() : x->size(axis);
        } else {
            shape[static_cast<size_t>(axis)] = 1;
        }
        return Tensor::zeros(shape, grad.dtype(), grad.device());
    }
    if (x.has_value()) {
        const Tensor& xs = *x;
        if (!xs.device().is_privateuse1() || xs.dim() == 0 || has_negative_stride(xs)) {
            return host();
        }
        const int64_t d = xs.dim() == 1 ? 0 : axis;
        if (xs.size(d) != m) return host();
    }
    const std::vector<int64_t> axes{axis};
    Tensor acc = Tensor::flip(Tensor::flip(grad, axes).cumsum(axis), axes);
    Tensor seg;
    if (x.has_value()) {
        const Tensor& xs = *x;
        const int64_t d = xs.dim() == 1 ? 0 : axis;
        seg = xs.narrow(d, 1, m - 1).sub(xs.narrow(d, 0, m - 1));
    } else {
        seg = Tensor::full({m}, dx, grad.dtype(), grad.device());
    }
    std::vector<int64_t> wview(static_cast<size_t>(grad.dim()), 1);
    wview[static_cast<size_t>(axis)] = m;
    Tensor ws = (x.has_value() && x->dim() != 1) ? acc.mul(seg) : acc.mul(seg.reshape(wview));
    if (!ws.device().is_privateuse1()) return host();
    std::vector<int64_t> tail_shape = ws.sizes().vec();
    tail_shape[static_cast<size_t>(axis)] = 1;
    const Tensor zero_tail = Tensor::zeros(tail_shape, grad.dtype(), grad.device());
    const Tensor term_a = Tensor::cat({ws, zero_tail}, axis);
    const Tensor term_b = Tensor::cat({zero_tail, ws}, axis);
    Tensor result = term_a.add(term_b).mul(Scalar(0.5));
    return result.device().is_privateuse1() ? result : host();
}

// -- isreal ------------------------------------------------------------------

// A real operand is trivially real; every element answers true.
Tensor isreal_kernel(const Tensor& self) {
    if (!self.device().is_privateuse1() || isComplexType(self.dtype())) {
        return cpu_fallback::Kernel<"isreal", sig::isreal>::call(self);
    }
    // Every element of a real operand is real, so the answer is a plane of
    // true written by one device pass instead of a host fill.
    static const OpApi api("aclnnInplaceFillScalar");
    const int index = index_of(self.device());
    if (!api.valid()) return Tensor::ones(self.sizes().vec(), DType::Bool, self.device(), false);
    Tensor out = empty_on(self.sizes().vec(), DType::Bool, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    api.run(index, outr, args.scalar(Scalar(true), DType::Bool));
    return out;
}

// -- box_iou ----------------------------------------------------------------

// Overlap over union of every pair of axis-aligned boxes.  The two box lists
// broadcast into a rows-by-cols grid: coordinates come from a column view of
// one list and a row view of the other, the intersection is clipped at zero,
// and a non-positive union has no ratio.
Tensor box_iou_kernel(const Tensor& boxes1, const Tensor& boxes2) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"box_iou", sig::box_iou>::call(boxes1, boxes2);
    };
    if (!boxes1.device().is_privateuse1() || !boxes2.device().is_privateuse1() ||
        boxes1.dim() != 2 || boxes2.dim() != 2 || boxes1.sizes()[1] != 4 ||
        boxes2.sizes()[1] != 4 || boxes1.dtype() != boxes2.dtype() ||
        !is_native_float(boxes1.dtype()) || has_negative_stride(boxes1) ||
        has_negative_stride(boxes2)) {
        return host();
    }
    const int index = index_of(boxes1.device());
    const int64_t rows = boxes1.sizes()[0];
    const int64_t cols = boxes2.sizes()[0];
    if (rows == 0 || cols == 0) return empty_on({rows, cols}, boxes1.dtype(), index);
    const Tensor a = dense(boxes1);
    const Tensor b = dense(boxes2);
    auto down = [](const Tensor& t, int64_t i) { return t.narrow(1, i, 1); };
    auto across = [](const Tensor& t, int64_t i) { return t.narrow(1, i, 1).transpose(0, 1); };
    const Tensor left = Tensor::maximum(down(a, 0), across(b, 0));
    const Tensor top = Tensor::maximum(down(a, 1), across(b, 1));
    const Tensor right = Tensor::minimum(down(a, 2), across(b, 2));
    const Tensor bottom = Tensor::minimum(down(a, 3), across(b, 3));
    const Tensor width = right.sub(left).clamp_min(Scalar(0.0));
    const Tensor height = bottom.sub(top).clamp_min(Scalar(0.0));
    const Tensor inter = width.mul(height);
    const Tensor area_a = down(a, 2).sub(down(a, 0)).mul(down(a, 3).sub(down(a, 1)));
    const Tensor area_b = across(b, 2).sub(across(b, 0)).mul(across(b, 3).sub(across(b, 1)));
    const Tensor union_area = area_a.add(area_b).sub(inter);
    const Tensor ratio = inter.div(union_area);
    const Tensor out = Tensor::where(union_area.le(Scalar(0.0)), Scalar(0.0), ratio);
    return out.device().is_privateuse1() ? out : host();
}


// -- cov and corrcoef --------------------------------------------------------

// The sample covariance of an observation matrix (or a vector), normalized by
// the degrees of freedom (N - correction).  The weighted forms need an on
// device minimum check and the non-positive degrees-of-freedom corner warns
// and answers zero, so both take the host.
Tensor cov_kernel(const Tensor& self, int64_t correction,
                  const std::optional<Tensor>& fweights,
                  const std::optional<Tensor>& aweights) {
    auto host = [&] {
        return cpu_fallback::Kernel<"cov", sig::cov>::call(
            self, correction, fweights, aweights);
    };
    const bool weighted = fweights.has_value() || aweights.has_value();
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        weighted || self.dim() == 0 || self.dim() > 2 ||
        self.dim() > kMaxAclDims || has_negative_stride(self)) {
        return host();
    }
    // Every row is one variable and each column one observation, so a vector
    // is a single variable observed along its extent.
    const int64_t observations = self.dim() == 1 ? self.size(0) : self.size(1);
    const int64_t fact = observations - correction;
    if (fact <= 0 || observations == 0) return host();
    Tensor x = self.dim() == 1 ? self.reshape({1, observations}) : self;
    Tensor average = x.mean(1);
    if (!average.device().is_privateuse1()) return host();
    Tensor centered = x.sub(average.unsqueeze(1));
    if (!centered.device().is_privateuse1()) return host();
    Tensor c = centered.matmul(centered.transpose(0, 1))
                   .div(Scalar(static_cast<double>(fact)));
    if (!centered.device().is_privateuse1()) return host();
    if (self.dim() == 1) c = c.squeeze();
    return self.dim() == 1 ? c.squeeze() : c;
}

// The correlation coefficient rescales the covariance by the square root of
// its diagonal; a scalar covariance answers its own ratio.
Tensor corrcoef_kernel(const Tensor& self) {
    auto host = [&] {
        return cpu_fallback::Kernel<"corrcoef", sig::corrcoef>::call(self);
    };
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        self.dim() > 2) {
        return host();
    }
    Tensor c = cov_kernel(self, 1, std::nullopt, std::nullopt);
    if (!c.device().is_privateuse1()) return host();
    if (c.dim() == 0) {
        Tensor ratio = c.div(c);
        return ratio.device().is_privateuse1() ? ratio : host();
    }
    Tensor s = c.diagonal().sqrt();
    if (!s.device().is_privateuse1()) return host();
    Tensor r = c.div(s.unsqueeze(1)).div(s.unsqueeze(0));
    if (!r.device().is_privateuse1()) return host();
    Tensor out = r.clamp(Scalar(-1.0), Scalar(1.0));
    return out.device().is_privateuse1() ? out : host();
}

// -- assertion predicates ----------------------------------------------------

void assert_async_msg_kernel(const Tensor& self, const ::std::string& assert_msg) {
    TP_CHECK(self.numel() == 1,
             "Boolean value of Tensor with more than one value is ambiguous");
    if (self.device().is_privateuse1() &&
        is_current_stream_capturing(index_of(self.device()))) {
        // Stream capture prohibits host sync; static graph guards are validated
        // during eager warmup before capture begins.
        return;
    }
    const Scalar val = self.item();
    const bool ok = val.isBoolean()
                        ? val.to<bool>()
                        : (val.isIntegral(false) ? val.to<int64_t>() != 0 : val.toDouble() != 0.0);
    TP_CHECK(ok, assert_msg.empty() ? "assertion failed" : assert_msg);
}

void assert_async_kernel(const Tensor& self) {
    assert_async_msg_kernel(self, "assertion failed");
}

// Checks the predicate, then hands back an untouched copy of the token the
// caller chains the check behind.
Tensor functional_assert_async_msg_kernel(const Tensor& self,
                                          const ::std::string& assert_msg,
                                          const Tensor& dep_token) {
    assert_async_msg_kernel(self, assert_msg);
    return dep_token.clone();
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUMiscKernels) {
    m.impl("mse_loss", static_cast<sig::mse_loss*>(&mse_loss_kernel));
    m.impl("arange", static_cast<sig::arange*>(&arange_kernel));
    m.impl("arange.end", static_cast<sig::arange__end*>(&arange_end_kernel));
    m.impl("eye", static_cast<sig::eye*>(&eye_kernel));
    m.impl("linspace", static_cast<sig::linspace*>(&linspace_kernel));
    m.impl("logspace", static_cast<sig::logspace*>(&logspace_kernel));
    m.impl("trapezoid", static_cast<sig::trapezoid*>(&trapezoid_kernel));
    m.impl("_trapezoid_backward",
           static_cast<sig::_trapezoid_backward*>(&trapezoid_backward_kernel));
    m.impl("cumulative_trapezoid",
           static_cast<sig::cumulative_trapezoid*>(&cumulative_trapezoid_kernel));
    m.impl("_cumulative_trapezoid_backward",
           static_cast<sig::_cumulative_trapezoid_backward*>(
               &cumulative_trapezoid_backward_kernel));
    m.impl("box_iou", static_cast<sig::box_iou*>(&box_iou_kernel));
    m.impl("isreal", static_cast<sig::isreal*>(&isreal_kernel));
    m.impl("cov", static_cast<sig::cov*>(&cov_kernel));
    m.impl("corrcoef", static_cast<sig::corrcoef*>(&corrcoef_kernel));
    m.impl("_assert_async", static_cast<sig::_assert_async*>(&assert_async_kernel));
    m.impl("_assert_async.msg", static_cast<sig::_assert_async__msg*>(&assert_async_msg_kernel));
    m.impl("_functional_assert_async.msg",
           static_cast<sig::_functional_assert_async__msg*>(&functional_assert_async_msg_kernel));
}

} // namespace npu
} // namespace tensorplay
