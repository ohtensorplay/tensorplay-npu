// Fused elementwise + normalization operators through the Ascend operator
// library: add_relu, add_rms_norm, add_layer_norm.  These combine a binary
// op with a normalization or activation in a single kernel, saving a
// device round-trip on the inference hot path.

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

// -- add_relu ----------------------------------------------------------------

const OpApi& add_relu_api() {
    static const OpApi api("aclnnAddRelu");
    return api;
}

Tensor add_relu_kernel(const Tensor& self, const Tensor& other) {
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        !is_native_float(self.dtype()) || self.dtype() != other.dtype() ||
        self.dim() > kMaxAclDims || other.dim() > kMaxAclDims ||
        has_negative_stride(self) || has_negative_stride(other) ||
        !add_relu_api().valid()) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    add_relu_api().run(index, sr, or_, args.scalar(1.0, dtype), outr);
    return out;
}

// -- add_rms_norm ------------------------------------------------------------

const OpApi& add_rms_norm_api() {
    static const OpApi api("aclnnAddRmsNorm");
    return api;
}

Tensor add_rms_norm_kernel(const Tensor& self, const Tensor& other, const Tensor& gamma,
                           double epsilon) {
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        !gamma.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        self.dtype() != other.dtype() || self.dtype() != gamma.dtype() ||
        self.dim() > kMaxAclDims || has_negative_stride(self) ||
        has_negative_stride(other) || has_negative_stride(gamma) ||
        !add_rms_norm_api().valid()) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor y = empty_on(shape, dtype, index);
    Tensor rstd = empty_on(shape, dtype, index);
    if (y.numel() == 0) return y;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef gr = args.tensor(gamma);
    const AclTensorRef yr = args.tensor(y);
    const AclTensorRef rr = args.tensor(rstd);
    add_rms_norm_api().run(index, sr, or_, gr, epsilon, yr, rr, AclTensorRef());
    return y;
}

// -- add_layer_norm ----------------------------------------------------------

const OpApi& add_layer_norm_api() {
    static const OpApi api("aclnnAddLayerNorm");
    return api;
}

Tensor add_layer_norm_kernel(const Tensor& self, const Tensor& other, const Tensor& gamma,
                             const Tensor& beta, double epsilon) {
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        !gamma.device().is_privateuse1() || !beta.device().is_privateuse1() ||
        !is_native_float(self.dtype()) || self.dtype() != other.dtype() ||
        self.dtype() != gamma.dtype() || self.dtype() != beta.dtype() ||
        self.dim() > kMaxAclDims || has_negative_stride(self) ||
        has_negative_stride(other) || has_negative_stride(gamma) ||
        has_negative_stride(beta) || !add_layer_norm_api().valid()) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor y = empty_on(shape, dtype, index);
    Tensor mean = empty_on(shape, dtype, index);
    Tensor rstd = empty_on(shape, dtype, index);
    if (y.numel() == 0) return y;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef gr = args.tensor(gamma);
    const AclTensorRef br = args.tensor(beta);
    const AclTensorRef yr = args.tensor(y);
    const AclTensorRef mr = args.tensor(mean);
    const AclTensorRef rr = args.tensor(rstd);
    add_layer_norm_api().run(index, sr, or_, gr, br, static_cast<aclTensor*>(nullptr),
                             epsilon, false, yr, mr, rr, AclTensorRef());
    return y;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUFusionKernels) {
    m.impl("add_relu", static_cast<sig::add_relu*>(&add_relu_kernel));
}

} // namespace npu
} // namespace tensorplay
