// Loss-scale updates for the device.
//
// The update is a scalar state machine driven by the overflows flag: on an
// overflow the scale backs off and the growth tracker resets; otherwise the
// tracker advances and, once it reaches the interval, the scale grows and the
// tracker resets again.  The flag and the tracker are single elements, so
// their values decide the branch on the host while the buffers themselves stay
// on the device and are written back in place.

#include <cstdint>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

bool amp_scalar(const Tensor& t, DType dtype) {
    return t.device().is_privateuse1() && t.dtype() == dtype && t.numel() == 1 &&
           !has_negative_stride(t);
}

Tensor& amp_update_scale_kernel(Tensor& self, Tensor& growth_tracker,
                                const Tensor& found_inf, double growth_factor,
                                double backoff_factor, int64_t growth_interval) {
    if (!amp_scalar(self, DType::Float32) || !amp_scalar(growth_tracker, DType::Int32) ||
        !amp_scalar(found_inf, DType::Float32)) {
        return cpu_fallback::Kernel<"_amp_update_scale_", sig::_amp_update_scale_>::call(
            self, growth_tracker, found_inf, growth_factor, backoff_factor,
            growth_interval);
    }
    const float scale = self.to(Device(DeviceType::CPU)).item().toDouble();
    const int64_t tracker = growth_tracker.to(Device(DeviceType::CPU)).item().to<int64_t>();
    int64_t next_tracker = tracker;
    float next_scale = scale;
    if (found_inf.to(Device(DeviceType::CPU)).item().toDouble() > 0.0) {
        next_scale = static_cast<float>(static_cast<double>(scale) * backoff_factor);
        next_tracker = 0;
    } else {
        next_tracker += 1;
        if (next_tracker == growth_interval) {
            next_scale = static_cast<float>(static_cast<double>(scale) * growth_factor);
            next_tracker = 0;
        }
    }
    self.fill_(Scalar(static_cast<double>(next_scale)));
    growth_tracker.fill_(Scalar(next_tracker));
    return self;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUAmpKernels) {
    m.impl("_amp_update_scale_",
           static_cast<sig::_amp_update_scale_*>(&amp_update_scale_kernel));
}

}  // namespace npu
}  // namespace tensorplay