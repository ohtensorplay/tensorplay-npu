// The contraction engine is a device-agnostic composition of view, reshape,
// matrix product and reduction, so the private-use backend answers the same
// entry point and lets every primitive dispatch on its own operands.

#include <string>
#include <vector>

#include "Dispatcher.h"
#include "Tensor.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace tpx {

// Defined by the contraction engine: a composition of permutation, reshape,
// matrix product and reduction over the operands' own devices.
Tensor einsum_kernel(const std::string& equation, const std::vector<Tensor>& operands,
                     const std::vector<int64_t>& path);

}  // namespace tpx

namespace npu {

namespace sig = kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUEinsumKernels) {
    m.impl("einsum", static_cast<sig::einsum*>(&tpx::einsum_kernel));
}

}  // namespace npu
}  // namespace tensorplay