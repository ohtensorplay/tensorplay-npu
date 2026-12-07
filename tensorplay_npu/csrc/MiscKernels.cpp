// Miscellaneous operators through the Ascend operator library:
// mse_loss, arange, eye, linspace.

#include <optional>
#include <string>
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

// -- arange -----------------------------------------------------------------

const OpApi& arange_api() {
    static const OpApi api("aclnnArange");
    return api;
}

Tensor arange_kernel(const Scalar& start, const Scalar& end, const Scalar& step,
                     DType dtype, ::std::optional<Device> device) {
    if (!device.has_value() || !device->is_privateuse1() ||
        !is_native_float(dtype) || !arange_api().valid()) {
        return cpu_fallback::Kernel<"arange", sig::arange>::call(start, end, step, dtype, device);
    }
    const int index = index_of(*device);
    const double start_v = start.toDouble();
    const double end_v = end.toDouble();
    const double step_v = step.toDouble();
    const int64_t n = static_cast<int64_t>(std::ceil((end_v - start_v) / step_v));
    const std::vector<int64_t> out_shape = {n > 0 ? n : 0};
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclScalarRef sr = args.scalar(start, dtype);
    const AclScalarRef er = args.scalar(end, dtype);
    const AclScalarRef stepr = args.scalar(step, dtype);
    const AclTensorRef outr = args.tensor(out);
    arange_api().run(index, sr, er, stepr, outr);
    return out;
}

// -- eye --------------------------------------------------------------------

const OpApi& eye_api() {
    static const OpApi api("aclnnEye");
    return api;
}

Tensor eye_kernel(int64_t n, int64_t m, DType dtype, ::std::optional<Device> device) {
    if (!device.has_value() || !device->is_privateuse1() ||
        !is_native_float(dtype) || !eye_api().valid()) {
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

// -- linspace ----------------------------------------------------------------

const OpApi& linspace_api() {
    static const OpApi api("aclnnLinspace");
    return api;
}

Tensor linspace_kernel(const Scalar& start, const Scalar& end, int64_t steps,
                       DType dtype, ::std::optional<Device> device) {
    if (!device.has_value() || !device->is_privateuse1() ||
        !is_native_float(dtype) || steps <= 0 || !linspace_api().valid()) {
        return cpu_fallback::Kernel<"linspace", sig::linspace>::call(start, end, steps, dtype, device);
    }
    const int index = index_of(*device);
    const std::vector<int64_t> out_shape = {steps};
    Tensor out = empty_on(out_shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclScalarRef sr = args.scalar(start, dtype);
    const AclScalarRef er = args.scalar(end, dtype);
    const AclTensorRef outr = args.tensor(out);
    linspace_api().run(index, sr, er, steps, outr);
    return out;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUMiscKernels) {
    m.impl("mse_loss", static_cast<sig::mse_loss*>(&mse_loss_kernel));
    m.impl("arange", static_cast<sig::arange*>(&arange_kernel));
    m.impl("eye", static_cast<sig::eye*>(&eye_kernel));
    m.impl("linspace", static_cast<sig::linspace*>(&linspace_kernel));
}

} // namespace npu
} // namespace tensorplay
