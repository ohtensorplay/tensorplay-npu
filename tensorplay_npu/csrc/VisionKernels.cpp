// Box-aligned region pooling through the Ascend operator library.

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

const OpApi& roi_align_api() {
    static const OpApi api("aclnnROIAlign");
    return api;
}

// The operator library spells the sampling density ``sample_num`` and the
// endpoint convention ``roi_end_mode``; the aligned spelling shifts the box by
// half a pixel instead of rounding it, which is the endpoint mode value 1.
Tensor roi_align_kernel(const Tensor& input, const Tensor& rois, double spatial_scale,
                        int64_t pooled_height, int64_t pooled_width, int64_t sampling_ratio,
                        bool aligned) {
    auto host = [&] {
        return cpu_fallback::Kernel<"roi_align", sig::roi_align>::call(
            input, rois, spatial_scale, pooled_height, pooled_width, sampling_ratio, aligned);
    };
    if (!input.device().is_privateuse1() || !rois.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || !is_native_float(rois.dtype()) ||
        input.dim() != 4 || rois.dim() != 2 || rois.size(1) != 5 || pooled_height < 1 ||
        pooled_width < 1 || sampling_ratio < 0 || has_negative_stride(input) ||
        has_negative_stride(rois) || !roi_align_api().valid()) {
        return host();
    }
    const int index = index_of(input.device());
    const std::vector<int64_t> out_shape = {rois.size(0), input.size(1), pooled_height,
                                            pooled_width};
    Tensor out = empty_on(out_shape, input.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef ir = args.tensor_format(input, ACL_FORMAT_NCHW);
    const AclTensorRef rr = args.tensor_format(rois, ACL_FORMAT_ND);
    const AclScalarRef scaler = args.scalar(Scalar(spatial_scale), DType::Float32);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_NCHW);
    roi_align_api().run(index, ir, rr, scaler, pooled_height, pooled_width, sampling_ratio,
                        aligned ? static_cast<int64_t>(1) : static_cast<int64_t>(0), outr);
    return out;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUVisionKernels) {
    m.impl("roi_align", static_cast<sig::roi_align*>(&roi_align_kernel));
}

}  // namespace npu
}  // namespace tensorplay