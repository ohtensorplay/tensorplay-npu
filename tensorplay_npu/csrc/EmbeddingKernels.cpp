// Bagged embedding reduction through the Ascend operator library.

#include <optional>
#include <tuple>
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

const OpApi& embedding_bag_api() {
    static const OpApi api("aclnnEmbeddingBag");
    return api;
}

bool index_dtype(DType dtype) {
    return dtype == DType::Int32 || dtype == DType::Int64;
}

// The launch reports the reduction output and three look-up side tables: the
// per-position bag index, the per-bag size and (in max mode) the winning
// position of every output element.
std::tuple<Tensor, Tensor, Tensor, Tensor> embedding_bag_impl(
        const Tensor& weight, const Tensor& indices, const Tensor& offsets,
        bool scale_grad_by_freq, int64_t mode, bool sparse,
        const std::optional<Tensor>& per_sample_weights, bool include_last_offset,
        int64_t padding_idx) {
    Tensor idx = cast_on_device(indices, DType::Int64);
    Tensor off = cast_on_device(offsets, DType::Int64);

    const int64_t num_bags =
        include_last_offset ? offsets.size(0) - 1 : offsets.size(0);
    const int64_t dim = weight.size(1);
    const int index_device = index_of(weight.device());

    Tensor output = empty_on({num_bags, dim}, weight.dtype(), index_device);
    Tensor offset2bag = empty_on({indices.numel()}, DType::Int64, index_device);
    Tensor bag_size = empty_on({num_bags}, DType::Int64, index_device);
    const bool max_mode = mode == 2;
    Tensor max_indices = max_mode ? empty_on({num_bags, dim}, DType::Int64, index_device)
                                  : empty_on({num_bags}, DType::Int64, index_device);
    if (!max_mode) max_indices.fill_(Scalar(0));

    AclArgs args;
    const AclTensorRef wr = args.tensor_format(weight, ACL_FORMAT_ND);
    const AclTensorRef ir = args.tensor_format(idx, ACL_FORMAT_ND);
    const AclTensorRef orr = args.tensor_format(off, ACL_FORMAT_ND);
    const AclMaybeTensorRef pr = args.maybe_tensor(per_sample_weights);
    const AclTensorRef outr = args.tensor_format(output, ACL_FORMAT_ND);
    const AclTensorRef o2br = args.tensor_format(offset2bag, ACL_FORMAT_ND);
    const AclTensorRef bsr = args.tensor_format(bag_size, ACL_FORMAT_ND);
    const AclTensorRef mir = args.tensor_format(max_indices, ACL_FORMAT_ND);
    embedding_bag_api().run(index_device, wr, ir, orr, scale_grad_by_freq, mode, sparse, pr,
                            include_last_offset, padding_idx, outr, o2br, bsr, mir);
    return {output, offset2bag, bag_size, max_indices};
}

bool composable(const Tensor& weight, const Tensor& indices, const Tensor& offsets,
                const std::optional<Tensor>& per_sample_weights, bool include_last_offset) {
    if (!weight.device().is_privateuse1() || !indices.device().is_privateuse1() ||
        !offsets.device().is_privateuse1() || weight.dim() != 2 || indices.dim() != 1 ||
        offsets.dim() != 1 || !is_native_float(weight.dtype()) ||
        !index_dtype(indices.dtype()) || !index_dtype(offsets.dtype()) ||
        has_negative_stride(weight) || has_negative_stride(indices) ||
        has_negative_stride(offsets) || !embedding_bag_api().valid()) {
        return false;
    }
    if (include_last_offset && offsets.size(0) < 1) return false;
    if (per_sample_weights.has_value() && per_sample_weights->defined() &&
        (!per_sample_weights->device().is_privateuse1() ||
         per_sample_weights->dtype() != weight.dtype())) {
        return false;
    }
    return true;
}

std::tuple<Tensor, Tensor, Tensor, Tensor> embedding_bag_kernel(
        const Tensor& weight, const Tensor& indices, const Tensor& offsets,
        bool scale_grad_by_freq, int64_t mode, bool sparse,
        const std::optional<Tensor>& per_sample_weights, bool include_last_offset) {
    auto host = [&] {
        return cpu_fallback::Kernel<"embedding_bag", sig::embedding_bag>::call(
            weight, indices, offsets, scale_grad_by_freq, mode, sparse, per_sample_weights,
            include_last_offset);
    };
    if (!composable(weight, indices, offsets, per_sample_weights, include_last_offset)) {
        return host();
    }
    return embedding_bag_impl(weight, indices, offsets, scale_grad_by_freq, mode, sparse,
                              per_sample_weights, include_last_offset, -1);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> embedding_bag_padding_kernel(
        const Tensor& weight, const Tensor& indices, const Tensor& offsets,
        bool scale_grad_by_freq, int64_t mode, bool sparse,
        const std::optional<Tensor>& per_sample_weights, bool include_last_offset,
        std::optional<int64_t> padding_idx) {
    auto host = [&] {
        return cpu_fallback::Kernel<"embedding_bag.padding_idx",
                                    sig::embedding_bag__padding_idx>::call(
            weight, indices, offsets, scale_grad_by_freq, mode, sparse, per_sample_weights,
            include_last_offset, padding_idx);
    };
    if (!composable(weight, indices, offsets, per_sample_weights, include_last_offset)) {
        return host();
    }
    return embedding_bag_impl(weight, indices, offsets, scale_grad_by_freq, mode, sparse,
                              per_sample_weights, include_last_offset,
                              padding_idx.value_or(-1));
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUEmbeddingKernels) {
    m.impl("embedding_bag", static_cast<sig::embedding_bag*>(&embedding_bag_kernel));
    m.impl("embedding_bag.padding_idx",
           static_cast<sig::embedding_bag__padding_idx*>(&embedding_bag_padding_kernel));
}

}  // namespace npu
}  // namespace tensorplay