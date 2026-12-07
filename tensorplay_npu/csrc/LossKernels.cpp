// Regression losses through the Ascend operator library.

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

const OpApi& smooth_l1_loss_api() {
    static const OpApi api("aclnnSmoothL1Loss");
    return api;
}

Tensor smooth_l1_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction,
                             double beta) {
    const bool native = self.device().is_privateuse1() && target.device().is_privateuse1() &&
                        is_native_float(self.dtype()) && self.dtype() == target.dtype() &&
                        self.sizes().vec() == target.sizes().vec() &&
                        self.dim() <= kMaxAclDims && !has_negative_stride(self) &&
                        !has_negative_stride(target) && smooth_l1_loss_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"smooth_l1_loss", sig::smooth_l1_loss>::call(
            self, target, reduction, beta);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    if (reduction == 0) {
        Tensor loss = empty_on(self.sizes().vec(), dtype, index);
        if (loss.numel() == 0) return loss;
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef targetr = args.tensor(target);
        const AclTensorRef lossr = args.tensor(loss);
        smooth_l1_loss_api().run(index, selfr, targetr, reduction,
                                 static_cast<float>(beta), lossr);
        return loss;
    }
    // mean/sum produce a 0-d result; the operator describes it as such.
    Tensor loss = empty_on({}, dtype, index);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef targetr = args.tensor(target);
    const AclTensorRef lossr = args.tensor_0d(loss);
    smooth_l1_loss_api().run(index, selfr, targetr, reduction, static_cast<float>(beta), lossr);
    return loss;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPULossKernels) {
    m.impl("smooth_l1_loss", static_cast<sig::smooth_l1_loss*>(&smooth_l1_loss_kernel));
}

} // namespace npu
} // namespace tensorplay
