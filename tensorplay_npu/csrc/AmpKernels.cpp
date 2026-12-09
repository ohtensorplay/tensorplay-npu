// Loss-scale updates for the device.
//
// The update is a scalar state machine driven by the overflows flag: on an
// overflow the scale backs off and the growth tracker resets; otherwise the
// tracker advances and, once it reaches the interval, the scale grows and the
// tracker resets again.  The flag and the tracker are single elements, so the
// whole step runs as one fused launch that reads and rewrites both state
// buffers in place, with no host round trip.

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
    static const OpApi api("aclnnAmpUpdateScale");
    if (!api.valid() || !amp_scalar(self, DType::Float32) ||
        !amp_scalar(growth_tracker, DType::Int32) || !amp_scalar(found_inf, DType::Float32)) {
        return cpu_fallback::Kernel<"_amp_update_scale_", sig::_amp_update_scale_>::call(
            self, growth_tracker, found_inf, growth_factor, backoff_factor,
            growth_interval);
    }
    // The fused update reads the two state scalars and writes the new values
    // back into the same buffers: both are single elements, so aliasing the
    // output with the state is safe and keeps the whole step on the device.
    const int index = index_of(self.device());
    AclArgs args;
    const AclTensorRef scale = args.tensor(self);
    const AclTensorRef tracker = args.tensor(growth_tracker);
    const AclTensorRef overflow = args.tensor(found_inf);
    api.run(index, scale, tracker, overflow, growth_factor, backoff_factor,
            growth_interval, scale, tracker);
    return self;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUAmpKernels) {
    m.impl("_amp_update_scale_",
           static_cast<sig::_amp_update_scale_*>(&amp_update_scale_kernel));
}

}  // namespace npu
}  // namespace tensorplay