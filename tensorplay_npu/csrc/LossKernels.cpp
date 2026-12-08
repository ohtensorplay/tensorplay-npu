// Regression losses through the Ascend operator library: smooth L1, L1,
// mean-squared error backward and the cross-entropy family.

#include <optional>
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

// -- loss family -------------------------------------------------------------

// A pair of elementwise operands the device can read together.  The dtype must
// agree, because the device reduction writes the operand's own type.
bool loss_pair(const Tensor& self, const Tensor& target) {
    return self.device().is_privateuse1() && target.device().is_privateuse1() &&
           self.dtype() == target.dtype() && is_native_float(self.dtype()) &&
           self.dim() <= kMaxAclDims && target.dim() <= kMaxAclDims &&
           !has_negative_stride(self) && !has_negative_stride(target);
}

// An optional companion plane (a weight) that the device can read.
bool loss_companion(const std::optional<Tensor>& t, DType dtype) {
    return !t.has_value() || !t->defined() ||
           (t->device().is_privateuse1() && t->dtype() == dtype &&
            t->dim() <= kMaxAclDims && !has_negative_stride(*t));
}

bool loss_reduction(int64_t reduction) { return reduction >= 0 && reduction <= 2; }

// The loss plane, or the 0-d total.  ``none`` is reduction 0.
Tensor loss_plane(const Tensor& self, const Tensor& target, DType dtype, int index,
                  int64_t reduction, bool broadcast_shape) {
    if (reduction != 0) return empty_on({}, dtype, index);
    std::vector<int64_t> shape = self.sizes().vec();
    if (broadcast_shape) shape = broadcast_shapes(self.sizes().vec(), target.sizes().vec());
    return empty_on(shape, dtype, index);
}

Tensor l1_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction) {
    static const OpApi api("aclnnL1Loss");
    if (!loss_pair(self, target) || !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"l1_loss", sig::l1_loss>::call(self, target, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape =
        broadcast_shapes(self.sizes().vec(), target.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"l1_loss", sig::l1_loss>::call(self, target, reduction);
    }
    Tensor out = loss_plane(self, target, dtype, index, reduction, true);
    if (reduction == 0 && out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclTensorRef outr = reduction == 0 ? args.tensor(out) : args.tensor_0d(out);
    api.run(index, sr, tr, reduction, outr);
    return out;
}

Tensor soft_margin_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction) {
    static const OpApi api("aclnnSoftMarginLoss");
    if (!loss_pair(self, target) || !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"soft_margin_loss", sig::soft_margin_loss>::call(
            self, target, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape =
        broadcast_shapes(self.sizes().vec(), target.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"soft_margin_loss", sig::soft_margin_loss>::call(
            self, target, reduction);
    }
    Tensor out = loss_plane(self, target, dtype, index, reduction, true);
    if (reduction == 0 && out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclTensorRef outr = reduction == 0 ? args.tensor(out) : args.tensor_0d(out);
    api.run(index, sr, tr, reduction, outr);
    return out;
}

Tensor kl_div_kernel(const Tensor& self, const Tensor& target, int64_t reduction,
                     bool log_target) {
    static const OpApi api("aclnnKlDiv");
    if (!loss_pair(self, target) || !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"kl_div", sig::kl_div>::call(self, target, reduction,
                                                                 log_target);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape =
        broadcast_shapes(self.sizes().vec(), target.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"kl_div", sig::kl_div>::call(self, target, reduction,
                                                                 log_target);
    }
    Tensor out = loss_plane(self, target, dtype, index, reduction, true);
    if (reduction == 0 && out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclTensorRef outr = reduction == 0 ? args.tensor(out) : args.tensor_0d(out);
    api.run(index, sr, tr, reduction, log_target, outr);
    return out;
}

Tensor binary_cross_entropy_kernel(const Tensor& self, const Tensor& target,
                                   const std::optional<Tensor>& weight, int64_t reduction) {
    static const OpApi api("aclnnBinaryCrossEntropy");
    if (!loss_pair(self, target) || !loss_companion(weight, self.dtype()) ||
        !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"binary_cross_entropy", sig::binary_cross_entropy>::call(
            self, target, weight, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = loss_plane(self, target, dtype, index, reduction, false);
    if (reduction == 0 && out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclMaybeTensorRef wr = args.maybe_tensor(weight);
    const AclTensorRef outr = reduction == 0 ? args.tensor(out) : args.tensor_0d(out);
    api.run(index, sr, tr, wr, reduction, outr);
    return out;
}

Tensor binary_cross_entropy_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                            const Tensor& target,
                                            const std::optional<Tensor>& weight,
                                            int64_t reduction) {
    static const OpApi api("aclnnBinaryCrossEntropyBackward");
    if (!loss_pair(self, target) || !loss_companion(weight, self.dtype()) ||
        !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"binary_cross_entropy_backward",
                                    sig::binary_cross_entropy_backward>::call(
            grad_output, self, target, weight, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = empty_on(broadcast_shapes(self.sizes().vec(), target.sizes().vec()), dtype,
                          index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef gr = args.tensor(grad_output);
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclMaybeTensorRef wr = args.maybe_tensor(weight);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, gr, sr, tr, wr, reduction, outr);
    return out;
}

Tensor binary_cross_entropy_with_logits_kernel(const Tensor& self, const Tensor& target,
                                               const std::optional<Tensor>& weight,
                                               const std::optional<Tensor>& pos_weight,
                                               int64_t reduction) {
    static const OpApi api("aclnnBinaryCrossEntropyWithLogits");
    const bool companion = loss_companion(weight, self.dtype()) &&
                           loss_companion(pos_weight, self.dtype());
    if (!loss_pair(self, target) || !companion || !loss_reduction(reduction) ||
        self.dtype() != DType::Float32 || !api.valid()) {
        return cpu_fallback::Kernel<"binary_cross_entropy_with_logits",
                                    sig::binary_cross_entropy_with_logits>::call(
            self, target, weight, pos_weight, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = loss_plane(self, target, dtype, index, reduction, false);
    if (reduction == 0 && out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclMaybeTensorRef wr = args.maybe_tensor(weight);
    const AclMaybeTensorRef pwr = args.maybe_tensor(pos_weight);
    const AclTensorRef outr = reduction == 0 ? args.tensor(out) : args.tensor_0d(out);
    api.run(index, sr, tr, wr, pwr, reduction, outr);
    return out;
}

// The gradient of the logit-fused form: the same weighted plane the forward
// pass reads, differentiated with respect to either operand.  The operator
// differs only in which operand it answers about, so one launch body serves
// both.
std::optional<Tensor> bce_logits_grad_on_device(const Tensor& grad_output, const Tensor& self,
                                                const Tensor& target,
                                                const std::optional<Tensor>& weight,
                                                const std::optional<Tensor>& pos_weight,
                                                int64_t reduction, const OpApi& api) {
    const bool companion = loss_companion(weight, self.dtype()) &&
                           loss_companion(pos_weight, self.dtype());
    if (!loss_pair(self, target) || !loss_companion(grad_output, self.dtype()) ||
        grad_output.dtype() != self.dtype() || !companion || !loss_reduction(reduction) ||
        !api.valid()) {
        return std::nullopt;
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    std::vector<int64_t> shape = broadcast_shapes(self.sizes().vec(), target.sizes().vec());
    shape = broadcast_shapes(shape, grad_output.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) return std::nullopt;
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef gr = args.tensor(grad_output);
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclMaybeTensorRef wr = args.maybe_tensor(weight);
    const AclMaybeTensorRef pwr = args.maybe_tensor(pos_weight);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, gr, sr, tr, wr, pwr, reduction, outr);
    return out;
}

Tensor binary_cross_entropy_with_logits_backward_kernel(
    const Tensor& grad_output, const Tensor& self, const Tensor& target,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& pos_weight,
    int64_t reduction) {
    static const OpApi api("aclnnBinaryCrossEntropyWithLogitsBackward");
    if (auto result = bce_logits_grad_on_device(grad_output, self, target, weight, pos_weight,
                                                reduction, api)) {
        return *result;
    }
    return cpu_fallback::Kernel<"binary_cross_entropy_with_logits_backward",
                                sig::binary_cross_entropy_with_logits_backward>::call(
        grad_output, self, target, weight, pos_weight, reduction);
}

Tensor binary_cross_entropy_with_logits_target_backward_kernel(
    const Tensor& grad_output, const Tensor& self, const Tensor& target,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& pos_weight,
    int64_t reduction) {
    static const OpApi api("aclnnBinaryCrossEntropyWithLogitsTargetBackward");
    if (auto result = bce_logits_grad_on_device(grad_output, self, target, weight, pos_weight,
                                                reduction, api)) {
        return *result;
    }
    return cpu_fallback::Kernel<"binary_cross_entropy_with_logits_target_backward",
                                sig::binary_cross_entropy_with_logits_target_backward>::call(
        grad_output, self, target, weight, pos_weight, reduction);
}

Tensor mse_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Tensor& target, int64_t reduction) {
    static const OpApi api("aclnnMseLossBackward");
    if (!loss_pair(self, target) || !is_native_float(grad_output.dtype()) ||
        grad_output.dtype() != self.dtype() || !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"mse_loss_backward", sig::mse_loss_backward>::call(
            grad_output, self, target, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    std::vector<int64_t> shape = broadcast_shapes(self.sizes().vec(), target.sizes().vec());
    shape = broadcast_shapes(shape, grad_output.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"mse_loss_backward", sig::mse_loss_backward>::call(
            grad_output, self, target, reduction);
    }
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef gr = args.tensor(grad_output);
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, gr, sr, tr, reduction, outr);
    return out;
}

// The slope is quadratic inside the width and linear outside it; the fused
// operator folds the width test, the reduction scale and the broadcast of
// the incoming gradient into one launch.
Tensor smooth_l1_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                      const Tensor& target, int64_t reduction, double beta) {
    static const OpApi api("aclnnSmoothL1LossBackward");
    if (!loss_pair(self, target) || !is_native_float(grad_output.dtype()) ||
        grad_output.dtype() != self.dtype() || !loss_reduction(reduction) || beta < 0 ||
        !api.valid()) {
        return cpu_fallback::Kernel<"smooth_l1_loss_backward",
                                    sig::smooth_l1_loss_backward>::call(
            grad_output, self, target, reduction, beta);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    std::vector<int64_t> shape = broadcast_shapes(self.sizes().vec(), target.sizes().vec());
    shape = broadcast_shapes(shape, grad_output.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"smooth_l1_loss_backward",
                                    sig::smooth_l1_loss_backward>::call(
            grad_output, self, target, reduction, beta);
    }
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef gr = args.tensor(grad_output);
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, gr, sr, tr, reduction, static_cast<float>(beta), outr);
    return out;
}

// -- multilabel margin loss --------------------------------------------------

// Each row scores one listed class against the rest; the operator also
// reports, in the input type, which entries of the target list were consumed.
std::tuple<Tensor, Tensor> multilabel_margin_loss_forward_kernel(
    const Tensor& self, const Tensor& target, int64_t reduction) {
    static const OpApi api("aclnnMultilabelMarginLoss");
    const int64_t self_dim = self.dim();
    const int64_t target_dim = target.dim();
    const bool self_shape = (self_dim == 2 && self.size(1) != 0) ||
                            (self_dim == 1 && self.size(0) != 0) || self_dim == 0;
    const bool target_shape =
        self_dim <= 1
            ? target_dim <= 1 && target.numel() == (self_dim == 0 ? 1 : self.size(0))
            : target_dim == 2 && target.size(0) == self.size(0) &&
                  target.size(1) == self.size(1);
    const bool target_dtype =
        target.dtype() == DType::Int64 || target.dtype() == DType::Int32;
    const bool native = self.device().is_privateuse1() &&
                        target.device().is_privateuse1() &&
                        is_native_float(self.dtype()) && target_dtype &&
                        loss_reduction(reduction) && self_shape && target_shape &&
                        self_dim <= kMaxAclDims && target_dim <= kMaxAclDims &&
                        self.numel() > 0 && !has_negative_stride(self) &&
                        !has_negative_stride(target) && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"multilabel_margin_loss_forward",
                                    sig::multilabel_margin_loss_forward>::call(
            self, target, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const bool scalar = reduction != 0 || target_dim <= 1;
    Tensor out = scalar ? empty_on({}, dtype, index)
                        : empty_on({self.size(0)}, dtype, index);
    Tensor is_target = empty_on(target.sizes().vec(), dtype, index);
    const Tensor x = self.is_contiguous() ? self : contiguous_on_device(self);
    const Tensor t = compute_operand(
        target.is_contiguous() ? target : contiguous_on_device(target), DType::Int64);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef tr = args.tensor(t);
    const AclTensorRef outr = scalar ? args.tensor_0d(out) : args.tensor(out);
    const AclTensorRef isr = args.tensor(is_target);
    api.run(index, xr, tr, reduction, outr, isr);
    return {out, is_target};
}

// -- huber and margin losses -------------------------------------------------

// A total over the loss plane: the mean or the sum, both of which the device
// reduction produces in the operand's own type.
Tensor reduce_plane(const Tensor& loss, int64_t reduction) {
    if (reduction == 0) return loss;
    return reduction == 1 ? loss.mean() : loss.sum();
}

// 0.5 d^2 inside the delta band and delta (|d| - delta/2) outside it.
Tensor huber_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction,
                         double delta) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"huber_loss", sig::huber_loss>::call(self, target, reduction,
                                                                          delta);
    };
    if (!loss_pair(self, target) || !loss_reduction(reduction) || delta <= 0.0 ||
        self.sizes().vec() != target.sizes().vec() || self.numel() == 0) {
        return host();
    }
    const Tensor diff = self.sub(target);
    const Tensor magnitude = diff.abs();
    const Tensor inside = diff.mul(diff).mul(Scalar(0.5));
    const Tensor outside = magnitude.sub(Scalar(0.5 * delta)).mul(Scalar(delta));
    const Tensor loss = Tensor::where(magnitude.le(Scalar(delta)), inside, outside);
    if (!loss.device().is_privateuse1()) return host();
    const Tensor out = reduce_plane(loss, reduction);
    return out.device().is_privateuse1() ? out : host();
}

// The gradient of the same piecewise function, scaled by the mean's divisor.
Tensor huber_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Tensor& target, int64_t reduction, double delta) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"huber_loss_backward", sig::huber_loss_backward>::call(
            grad_output, self, target, reduction, delta);
    };
    if (!loss_pair(self, target) || !loss_reduction(reduction) || delta <= 0.0 ||
        self.sizes().vec() != target.sizes().vec() || self.numel() == 0 ||
        !grad_output.device().is_privateuse1() || grad_output.dtype() != self.dtype() ||
        grad_output.dim() > kMaxAclDims || has_negative_stride(grad_output)) {
        return host();
    }
    const Tensor diff = self.sub(target);
    const Tensor slope = Tensor::where(diff.abs().le(Scalar(delta)), diff,
                                       diff.sign().mul(Scalar(delta)));
    Tensor g = slope.mul(grad_output);
    if (reduction == 1) g = g.div(Scalar(static_cast<double>(self.numel())));
    return g.device().is_privateuse1() ? g : host();
}

// max(0, margin - (a - b) t), clamped at zero from below.
Tensor margin_ranking_loss_kernel(const Tensor& input1, const Tensor& input2,
                                  const Tensor& target, double margin, int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"margin_ranking_loss", sig::margin_ranking_loss>::call(
            input1, input2, target, margin, reduction);
    };
    if (!loss_pair(input1, input2) || !loss_pair(input1, target) ||
        !loss_reduction(reduction) || input1.sizes().vec() != input2.sizes().vec() ||
        input1.sizes().vec() != target.sizes().vec() || input1.numel() == 0) {
        return host();
    }
    const Tensor shifted = input2.sub(input1).mul(target).add(Scalar(margin));
    const Tensor loss = Tensor::where(shifted.lt(Scalar(0.0)), Scalar(0.0), shifted);
    if (!loss.device().is_privateuse1()) return host();
    const Tensor out = reduce_plane(loss, reduction);
    return out.device().is_privateuse1() ? out : host();
}

// x when the target lane is 1, max(0, margin - x) when it is -1, and their sum
// for any other lane.
Tensor hinge_embedding_loss_kernel(const Tensor& input, const Tensor& target, double margin,
                                   int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"hinge_embedding_loss", sig::hinge_embedding_loss>::call(
            input, target, margin, reduction);
    };
    if (!loss_pair(input, target) || !loss_reduction(reduction) ||
        input.sizes().vec() != target.sizes().vec() || input.numel() == 0) {
        return host();
    }
    const Tensor zero = input.mul(Scalar(0.0));
    const Tensor slack = input.neg().add(Scalar(margin));
    const Tensor clamped = Tensor::where(slack.lt(Scalar(0.0)), Scalar(0.0), slack);
    const Tensor margin_part = Tensor::where(target.ne(Scalar(1.0)), clamped, zero);
    const Tensor self_part = Tensor::where(target.ne(Scalar(-1.0)), input, zero);
    const Tensor loss = margin_part.add(self_part);
    if (!loss.device().is_privateuse1()) return host();
    const Tensor out = reduce_plane(loss, reduction);
    return out.device().is_privateuse1() ? out : host();
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPULossKernels) {
    m.impl("smooth_l1_loss", static_cast<sig::smooth_l1_loss*>(&smooth_l1_loss_kernel));
    m.impl("l1_loss", static_cast<sig::l1_loss*>(&l1_loss_kernel));
    m.impl("huber_loss", static_cast<sig::huber_loss*>(&huber_loss_kernel));
    m.impl("huber_loss_backward", static_cast<sig::huber_loss_backward*>(&huber_loss_backward_kernel));
    m.impl("margin_ranking_loss", static_cast<sig::margin_ranking_loss*>(&margin_ranking_loss_kernel));
    m.impl("hinge_embedding_loss", static_cast<sig::hinge_embedding_loss*>(&hinge_embedding_loss_kernel));
    m.impl("soft_margin_loss", static_cast<sig::soft_margin_loss*>(&soft_margin_loss_kernel));
    m.impl("kl_div", static_cast<sig::kl_div*>(&kl_div_kernel));
    m.impl("binary_cross_entropy",
           static_cast<sig::binary_cross_entropy*>(&binary_cross_entropy_kernel));
    m.impl("binary_cross_entropy_backward",
           static_cast<sig::binary_cross_entropy_backward*>(&binary_cross_entropy_backward_kernel));
    m.impl("binary_cross_entropy_with_logits",
           static_cast<sig::binary_cross_entropy_with_logits*>(
               &binary_cross_entropy_with_logits_kernel));
    m.impl("binary_cross_entropy_with_logits_backward",
           static_cast<sig::binary_cross_entropy_with_logits_backward*>(
               &binary_cross_entropy_with_logits_backward_kernel));
    m.impl("binary_cross_entropy_with_logits_target_backward",
           static_cast<sig::binary_cross_entropy_with_logits_target_backward*>(
               &binary_cross_entropy_with_logits_target_backward_kernel));
    m.impl("mse_loss_backward",
           static_cast<sig::mse_loss_backward*>(&mse_loss_backward_kernel));
    m.impl("smooth_l1_loss_backward",
           static_cast<sig::smooth_l1_loss_backward*>(&smooth_l1_loss_backward_kernel));
    m.impl("multilabel_margin_loss_forward",
           static_cast<sig::multilabel_margin_loss_forward*>(
               &multilabel_margin_loss_forward_kernel));
}

} // namespace npu
} // namespace tensorplay
