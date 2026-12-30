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

std::tuple<Tensor, Tensor, Tensor, Tensor> _embedding_bag_kernel(
        const Tensor& weight, const Tensor& indices, const Tensor& offsets,
        bool scale_grad_by_freq, int64_t mode, bool sparse,
        const std::optional<Tensor>& per_sample_weights, bool include_last_offset,
        int64_t padding_idx) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_embedding_bag", sig::_embedding_bag>::call(
            weight, indices, offsets, scale_grad_by_freq, mode, sparse, per_sample_weights,
            include_last_offset, padding_idx);
    };
    if (!composable(weight, indices, offsets, per_sample_weights, include_last_offset)) {
        return host();
    }
    return embedding_bag_impl(weight, indices, offsets, scale_grad_by_freq, mode, sparse,
                              per_sample_weights, include_last_offset, padding_idx);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> _embedding_bag_forward_only_kernel(
        const Tensor& weight, const Tensor& indices, const Tensor& offsets,
        bool scale_grad_by_freq, int64_t mode, bool sparse,
        const std::optional<Tensor>& per_sample_weights, bool include_last_offset,
        int64_t padding_idx) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_embedding_bag_forward_only",
                                    sig::_embedding_bag_forward_only>::call(
            weight, indices, offsets, scale_grad_by_freq, mode, sparse, per_sample_weights,
            include_last_offset, padding_idx);
    };
    if (!composable(weight, indices, offsets, per_sample_weights, include_last_offset)) {
        return host();
    }
    return embedding_bag_impl(weight, indices, offsets, scale_grad_by_freq, mode, sparse,
                              per_sample_weights, include_last_offset, padding_idx);
}

// Native NPU dense backward for embedding_bag (mode: 0=sum, 1=mean, 2=max).
Tensor _embedding_bag_dense_backward_kernel(
        const Tensor& grad_output, const Tensor& indices, const Tensor& offset2bag,
        const Tensor& bag_size, const Tensor& maximum_indices, int64_t num_weights,
        bool scale_grad_by_freq, int64_t mode,
        const std::optional<Tensor>& per_sample_weights, int64_t padding_idx) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_embedding_bag_dense_backward",
                                    sig::_embedding_bag_dense_backward>::call(
            grad_output, indices, offset2bag, bag_size, maximum_indices, num_weights,
            scale_grad_by_freq, mode, per_sample_weights, padding_idx);
    };
    const bool has_psw = per_sample_weights.has_value() && per_sample_weights->defined();
    if (!grad_output.device().is_privateuse1() || !indices.device().is_privateuse1() ||
        !offset2bag.device().is_privateuse1() || !bag_size.device().is_privateuse1() ||
        !is_native_float(grad_output.dtype()) || grad_output.dim() != 2 ||
        !index_dtype(indices.dtype()) || !index_dtype(offset2bag.dtype()) ||
        scale_grad_by_freq || mode < 0 || mode > 2 ||
        (mode == 2 && !maximum_indices.device().is_privateuse1()) ||
        (has_psw && (!per_sample_weights->device().is_privateuse1() ||
                     per_sample_weights->dtype() != grad_output.dtype()))) {
        return host();
    }
    const int dev_idx = index_of(grad_output.device());
    const int64_t dim = grad_output.size(1);
    Tensor grad_weight = empty_on({num_weights, dim}, grad_output.dtype(), dev_idx);
    if (grad_weight.numel() > 0) grad_weight.zero_();
    if (indices.numel() == 0 || grad_output.numel() == 0) return grad_weight;

    if (mode == 2) {
        // Max mode: maximum_indices has shape [num_bags, dim] pointing to weight rows.
        Tensor max_idx = cast_on_device(maximum_indices, DType::Int64);
        Tensor valid = max_idx.ge(Scalar(0));
        if (padding_idx >= 0) {
            valid = valid.logical_and(max_idx.ne(Scalar(padding_idx)));
        }
        Tensor safe_idx = Tensor::where(valid, max_idx, Scalar(0));
        Tensor masked_grad = Tensor::where(valid, grad_output, Scalar(0.0));
        grad_weight.scatter_add_(0, safe_idx, masked_grad);
        return grad_weight;
    }

    // Sum (mode=0) and Mean (mode=1).
    Tensor bag_grad = grad_output;
    if (mode == 1) {
        Tensor denom = cast_on_device(bag_size, grad_output.dtype()).clamp_min(Scalar(1.0));
        bag_grad = grad_output.div(denom.unsqueeze(1));
    }
    Tensor o2b = cast_on_device(offset2bag, DType::Int64);
    Tensor idx = cast_on_device(indices, DType::Int64);
    Tensor src = bag_grad.index_select(0, o2b);
    if (has_psw) {
        src = src.mul(per_sample_weights->unsqueeze(1));
    }
    if (padding_idx >= 0) {
        Tensor keep = idx.ne(Scalar(padding_idx)).unsqueeze(1);
        src = Tensor::where(keep, src, Scalar(0.0));
    }
    grad_weight.index_add_(0, idx, src);
    return grad_weight;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUEmbeddingKernels) {
    m.impl("embedding_bag", static_cast<sig::embedding_bag*>(&embedding_bag_kernel));
    m.impl("embedding_bag.padding_idx",
           static_cast<sig::embedding_bag__padding_idx*>(&embedding_bag_padding_kernel));
    m.impl("_embedding_bag", static_cast<sig::_embedding_bag*>(&_embedding_bag_kernel));
    m.impl("_embedding_bag_forward_only",
           static_cast<sig::_embedding_bag_forward_only*>(&_embedding_bag_forward_only_kernel));
    m.impl("_embedding_bag_dense_backward",
           static_cast<sig::_embedding_bag_dense_backward*>(
               &_embedding_bag_dense_backward_kernel));
}

}  // namespace npu
}  // namespace tensorplay