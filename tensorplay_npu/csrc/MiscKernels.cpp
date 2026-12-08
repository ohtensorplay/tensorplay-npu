// Miscellaneous operators through the Ascend operator library: mse_loss,
// arange, eye, linspace, trapezoid and the realness predicate.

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

// -- isreal ------------------------------------------------------------------

// A real operand is trivially real; every element answers true.
Tensor isreal_kernel(const Tensor& self) {
    if (!self.device().is_privateuse1() || isComplexType(self.dtype())) {
        return cpu_fallback::Kernel<"isreal", sig::isreal>::call(self);
    }
    return Tensor::ones(self.sizes().vec(), DType::Bool, self.device(), false);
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
    m.impl("isreal", static_cast<sig::isreal*>(&isreal_kernel));
}

} // namespace npu
} // namespace tensorplay
