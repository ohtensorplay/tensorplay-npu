// Regression losses through the Ascend operator library: smooth L1, L1,
// mean-squared error backward and the cross-entropy family.

#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "TpxOps.h"
#include "Utils.h"
#include "tensorplay/ops/KernelSignatures.h"
#include "tensorplay/ops/TensorRedispatchGenerated.h"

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
    // An integer target promotes to the floating type the loss is reported in.
    const bool native = self.device().is_privateuse1() && target.device().is_privateuse1() &&
                        self.sizes().vec() == target.sizes().vec() &&
                        self.dim() <= kMaxAclDims && !has_negative_stride(self) &&
                        !has_negative_stride(target) && smooth_l1_loss_api().valid() &&
                        is_native_float(binary_result_dtype(self, target));
    if (!native) {
        return cpu_fallback::Kernel<"smooth_l1_loss", sig::smooth_l1_loss>::call(
            self, target, reduction, beta);
    }
    const int index = index_of(self.device());
    const DType dtype = binary_result_dtype(self, target);
    const Tensor self_op = compute_operand(self, dtype);
    const Tensor target_op = compute_operand(target, dtype);
    if (!self_op.device().is_privateuse1() || !target_op.device().is_privateuse1()) {
        return cpu_fallback::Kernel<"smooth_l1_loss", sig::smooth_l1_loss>::call(
            self, target, reduction, beta);
    }
    if (reduction == 0) {
        Tensor loss = empty_on(self_op.sizes().vec(), dtype, index);
        if (loss.numel() == 0) return loss;
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self_op);
        const AclTensorRef targetr = args.tensor(target_op);
        const AclTensorRef lossr = args.tensor(loss);
        smooth_l1_loss_api().run(index, selfr, targetr, reduction,
                                 static_cast<float>(beta), lossr);
        return loss;
    }
    // mean/sum produce a 0-d result; the operator describes it as such.
    Tensor loss = empty_on({}, dtype, index);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self_op);
    const AclTensorRef targetr = args.tensor(target_op);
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

// A pair the device can read together.  The operator takes one type, so an
// integer target -- which every loss schema allows -- promotes to the floating
// type the loss is reported in, exactly as the front end promotes it.
struct LossOperands {
    DType dtype;
    Tensor self;
    Tensor target;
};

std::optional<LossOperands> loss_operands(const Tensor& self, const Tensor& target) {
    if (!self.device().is_privateuse1() || !target.device().is_privateuse1()) return std::nullopt;
    if (self.dim() > kMaxAclDims || target.dim() > kMaxAclDims) return std::nullopt;
    if (has_negative_stride(self) || has_negative_stride(target)) return std::nullopt;
    const DType dtype = binary_result_dtype(self, target);
    if (!is_native_float(dtype)) return std::nullopt;
    LossOperands operands{dtype, compute_operand(self, dtype), compute_operand(target, dtype)};
    if (!operands.self.device().is_privateuse1() || !operands.target.device().is_privateuse1()) {
        return std::nullopt;
    }
    return operands;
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
    // An integer target is read as a value, not as a label: it promotes to the
    // floating type the loss is reported in, exactly as the front end does.
    const bool mixed = self.device().is_privateuse1() && target.device().is_privateuse1() &&
                       self.dim() <= kMaxAclDims && target.dim() <= kMaxAclDims &&
                       !has_negative_stride(self) && !has_negative_stride(target) &&
                       is_native_float(binary_result_dtype(self, target));
    if (!mixed || !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"l1_loss", sig::l1_loss>::call(self, target, reduction);
    }
    const int index = index_of(self.device());
    const DType dtype = binary_result_dtype(self, target);
    const Tensor self_op = compute_operand(self, dtype);
    const Tensor target_op = compute_operand(target, dtype);
    if (!self_op.device().is_privateuse1() || !target_op.device().is_privateuse1()) {
        return cpu_fallback::Kernel<"l1_loss", sig::l1_loss>::call(self, target, reduction);
    }
    const std::vector<int64_t> shape =
        broadcast_shapes(self_op.sizes().vec(), target_op.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"l1_loss", sig::l1_loss>::call(self, target, reduction);
    }
    Tensor out = loss_plane(self_op, target_op, dtype, index, reduction, true);
    if (reduction == 0 && out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self_op);
    const AclTensorRef tr = args.tensor(target_op);
    const AclTensorRef outr = reduction == 0 ? args.tensor(out) : args.tensor_0d(out);
    api.run(index, sr, tr, reduction, outr);
    return out;
}

Tensor soft_margin_loss_kernel(const Tensor& self, const Tensor& target, int64_t reduction) {
    static const OpApi api("aclnnSoftMarginLoss");
    const std::optional<LossOperands> operands = loss_operands(self, target);
    if (!operands || !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"soft_margin_loss", sig::soft_margin_loss>::call(
            self, target, reduction);
    }
    const auto& [dtype, self_op, target_op] = operands.value();
    const int index = index_of(self.device());
    const std::vector<int64_t> shape =
        broadcast_shapes(self_op.sizes().vec(), target_op.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"soft_margin_loss", sig::soft_margin_loss>::call(
            self, target, reduction);
    }
    Tensor out = loss_plane(self_op, target_op, dtype, index, reduction, true);
    if (reduction == 0 && out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self_op);
    const AclTensorRef tr = args.tensor(target_op);
    const AclTensorRef outr = reduction == 0 ? args.tensor(out) : args.tensor_0d(out);
    api.run(index, sr, tr, reduction, outr);
    return out;
}

Tensor kl_div_kernel(const Tensor& self, const Tensor& target, int64_t reduction,
                     bool log_target) {
    static const OpApi api("aclnnKlDiv");
    const std::optional<LossOperands> operands = loss_operands(self, target);
    if (!operands || !loss_reduction(reduction) || !api.valid()) {
        return cpu_fallback::Kernel<"kl_div", sig::kl_div>::call(self, target, reduction,
                                                                 log_target);
    }
    const auto& [dtype, self_op, target_op] = operands.value();
    const int index = index_of(self.device());
    const std::vector<int64_t> shape =
        broadcast_shapes(self_op.sizes().vec(), target_op.sizes().vec());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"kl_div", sig::kl_div>::call(self, target, reduction,
                                                                 log_target);
    }
    Tensor out = loss_plane(self_op, target_op, dtype, index, reduction, true);
    if (reduction == 0 && out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self_op);
    const AclTensorRef tr = args.tensor(target_op);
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
    // A target of whole numbers is a value here, not a label: it promotes to
    // the floating type the loss is reported in, as the front end does.
    const std::optional<LossOperands> pair = loss_operands(input1, target);
    if (!pair || !loss_reduction(reduction) ||
        input1.sizes().vec() != input2.sizes().vec() ||
        input1.sizes().vec() != target.sizes().vec() || input1.numel() == 0) {
        return host();
    }
    const Tensor other = compute_operand(input2, pair->dtype);
    if (!other.device().is_privateuse1()) return host();
    const Tensor shifted = other.sub(pair->self).mul(pair->target).add(Scalar(margin));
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
    // The target carries the +1/-1 marks, so a whole-number target promotes.
    const std::optional<LossOperands> pair = loss_operands(input, target);
    if (!pair || !loss_reduction(reduction) ||
        input.sizes().vec() != target.sizes().vec() || input.numel() == 0) {
        return host();
    }
    const Tensor self = pair->self;
    const Tensor t = pair->target;
    const Tensor zero = self.mul(Scalar(0.0));
    const Tensor slack = self.neg().add(Scalar(margin));
    const Tensor clamped = Tensor::where(slack.lt(Scalar(0.0)), Scalar(0.0), slack);
    const Tensor margin_part = Tensor::where(t.ne(Scalar(1.0)), clamped, zero);
    const Tensor self_part = Tensor::where(t.ne(Scalar(-1.0)), self, zero);
    const Tensor loss = margin_part.add(self_part);
    if (!loss.device().is_privateuse1()) return host();
    const Tensor out = reduce_plane(loss, reduction);
    return out.device().is_privateuse1() ? out : host();
}

// -- cosine embedding loss ----------------------------------------------------

// One minus the cosine between paired rows, or the margin-relative cosine when
// the pair is labelled dissimilar; any other label contributes nothing.
Tensor cosine_embedding_loss_kernel(const Tensor& input1, const Tensor& input2,
                                    const Tensor& target, double margin, int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"cosine_embedding_loss", sig::cosine_embedding_loss>::call(
            input1, input2, target, margin, reduction);
    };
    if (!loss_pair(input1, input2) || !loss_reduction(reduction) || input1.dim() != 2 ||
        input1.sizes().vec() != input2.sizes().vec() || !target.device().is_privateuse1() ||
        target.numel() != input1.size(0) || input1.numel() == 0 ||
        has_negative_stride(target)) {
        return host();
    }
    const int64_t rows = input1.size(0);
    const Tensor t = target.dim() == 1 ? target : target.reshape({rows});
    const std::vector<int64_t> axes{1};
    const Tensor n1 = input1.mul(input1).sum(axes, false);
    const Tensor n2 = input2.mul(input2).sum(axes, false);
    const Tensor d = n1.mul(n2).sqrt();
    const Tensor cos = input1.mul(input2).sum(axes, false).div(d);
    if (!cos.device().is_privateuse1()) return host();
    const Tensor same = cos.neg().add(Scalar(1.0));
    const Tensor apart = cos.sub(Scalar(margin)).clamp_min(Scalar(0.0));
    const Tensor loss = Tensor::where(
        t.eq(Scalar(1.0)), same,
        Tensor::where(t.eq(Scalar(-1.0)), apart, cos.mul(Scalar(0.0))));
    if (!loss.device().is_privateuse1()) return host();
    const Tensor out = reduce_plane(loss, reduction);
    return out.device().is_privateuse1() ? out : host();
}

// The slope of the row loss with respect to the cosine scales both input rows;
// the mean reduction folds its 1/rows into the same factor.
std::tuple<Tensor, Tensor> cosine_embedding_loss_backward_kernel(
    const Tensor& grad_output, const Tensor& input1, const Tensor& input2,
    const Tensor& target, double margin, int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"cosine_embedding_loss_backward",
                                    sig::cosine_embedding_loss_backward>::call(
            grad_output, input1, input2, target, margin, reduction);
    };
    if (!loss_pair(input1, input2) || !loss_reduction(reduction) || input1.dim() != 2 ||
        input1.sizes().vec() != input2.sizes().vec() || !target.device().is_privateuse1() ||
        target.numel() != input1.size(0) || input1.numel() == 0 ||
        !grad_output.device().is_privateuse1() || grad_output.dtype() != input1.dtype() ||
        (grad_output.numel() != 1 && grad_output.numel() != input1.size(0)) ||
        has_negative_stride(target) || has_negative_stride(grad_output)) {
        return host();
    }
    const int64_t rows = input1.size(0);
    const DType dtype = input1.dtype();
    const Tensor t = target.dim() == 1 ? target : target.reshape({rows});
    const std::vector<int64_t> axes{1};
    const Tensor n1 = input1.mul(input1).sum(axes, false);
    const Tensor n2 = input2.mul(input2).sum(axes, false);
    const Tensor d = n1.mul(n2).sqrt().clamp_min(Scalar(1e-12));
    const Tensor cos = input1.mul(input2).sum(axes, false).div(d);
    const Tensor ones = Tensor::ones({rows}, dtype, input1.device());
    const Tensor dl = Tensor::where(
        t.eq(Scalar(1.0)), ones.neg(),
        Tensor::where(t.eq(Scalar(-1.0)),
                      cast_on_device(cos.sub(Scalar(margin)).gt(Scalar(0.0)), dtype),
                      ones.mul(Scalar(0.0))));
    if (!dl.device().is_privateuse1()) return host();
    const double scale = reduction == 1 ? 1.0 / static_cast<double>(rows) : 1.0;
    const Tensor w = dl.mul(grad_output).mul(Scalar(scale)).unsqueeze(1);
    const Tensor c = cos.unsqueeze(1);
    const Tensor g1 =
        input2.div(d.unsqueeze(1)).sub(c.mul(input1.div(n1.unsqueeze(1)))).mul(w);
    const Tensor g2 =
        input1.div(d.unsqueeze(1)).sub(c.mul(input2.div(n2.unsqueeze(1)))).mul(w);
    if (!g1.device().is_privateuse1() || !g2.device().is_privateuse1()) return host();
    return std::make_tuple(g1, g2);
}

// -- Poisson and multilabel losses -------------------------------------------

// A floating type that is accumulated in a wider lane: half-wide operands and
// whole numbers answer at single precision, double stays double.
DType soft_loss_dtype(DType dtype) {
    return dtype == DType::Float64 ? DType::Float64 : DType::Float32;
}

// The Poisson negative log likelihood.  A log-rate input enters through its
// exponential, a rate input through a logarithm; the optional Stirling term
// only applies to a target above one.
Tensor poisson_nll_loss_kernel(const Tensor& input, const Tensor& target, bool log_input,
                               bool full, double eps, int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"poisson_nll_loss", sig::poisson_nll_loss>::call(
            input, target, log_input, full, eps, reduction);
    };
    // Counts arrive as whole numbers and are read as values.
    const std::optional<LossOperands> pair = loss_operands(input, target);
    if (!pair || !loss_reduction(reduction) ||
        input.sizes().vec() != target.sizes().vec() || input.numel() == 0) {
        return host();
    }
    const Tensor t = pair->target;
    const Tensor x = pair->self;
    Tensor loss = log_input
                      ? x.exp().sub(t.mul(x))
                      : x.sub(t.mul(x.add(Scalar(eps)).log()));
    if (!loss.device().is_privateuse1()) return host();
    if (full) {
        const Tensor positive = t.gt(Scalar(1.0));
        const Tensor safe = Tensor::where(positive, t, Tensor::ones_like(t));
        const Tensor stirling =
            Tensor::xlogy(t, safe)
                .sub(safe)
                .add(safe.mul(Scalar(6.28318530717958647692)).log().mul(Scalar(0.5)))
                .mul(cast_on_device(positive, x.dtype()));
        loss = loss.add(stirling);
        if (!loss.device().is_privateuse1()) return host();
    }
    const Tensor out = reduce_plane(loss, reduction);
    return out.device().is_privateuse1() ? out : host();
}

// The gradient of the same likelihood with respect to the input; the Stirling
// term does not depend on it.
Tensor poisson_nll_loss_backward_kernel(const Tensor& grad_output, const Tensor& input,
                                        const Tensor& target, bool log_input, bool full,
                                        double eps, int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"poisson_nll_loss_backward",
                                    sig::poisson_nll_loss_backward>::call(
            grad_output, input, target, log_input, full, eps, reduction);
    };
    (void)full;
    const std::optional<LossOperands> pair = loss_operands(input, target);
    if (!pair || !loss_reduction(reduction) ||
        input.sizes().vec() != target.sizes().vec() || input.numel() == 0 ||
        !grad_output.device().is_privateuse1() || grad_output.dtype() != input.dtype() ||
        grad_output.dim() > kMaxAclDims || has_negative_stride(grad_output)) {
        return host();
    }
    const Tensor t = pair->target;
    const Tensor x = pair->self;
    const Tensor slope = log_input
                             ? x.exp().sub(t)
                             : t.div(x.add(Scalar(eps))).neg().add(Scalar(1.0));
    Tensor g = slope.mul(grad_output);
    if (reduction == 1) g = g.div(Scalar(static_cast<double>(input.numel())));
    return g.device().is_privateuse1() ? g : host();
}

// Every row of classes is scored by its mean cross entropy against the target,
// and the reduced forms fold the rows.
Tensor multilabel_soft_margin_loss_kernel(const Tensor& input, const Tensor& target,
                                          int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"multilabel_soft_margin_loss",
                                    sig::multilabel_soft_margin_loss>::call(input, target,
                                                                            reduction);
    };
    if (!loss_pair(input, target) || !loss_reduction(reduction) || input.dim() == 0 ||
        input.sizes().vec() != target.sizes().vec() || input.numel() == 0) {
        return host();
    }
    const int64_t width = input.size(-1);
    if (width == 0) return host();
    const DType out_dtype = soft_loss_dtype(input.dtype());
    const Tensor x = compute_operand(input, out_dtype);
    const Tensor t = compute_operand(target, out_dtype);
    if (!x.device().is_privateuse1() || !t.device().is_privateuse1()) return host();
    const Tensor plane =
        x.neg().softplus().mul(t).add(x.softplus().mul(t.neg().add(Scalar(1.0))));
    if (!plane.device().is_privateuse1()) return host();
    const Tensor per_row =
        plane.sum(std::vector<int64_t>{x.dim() - 1}, false).div(Scalar(static_cast<double>(width)));
    if (!per_row.device().is_privateuse1()) return host();
    Tensor out = per_row;
    if (reduction != 0) {
        const Tensor total = per_row.sum();
        if (!total.device().is_privateuse1()) return host();
        out = reduction == 2 ? total
                             : total.div(Scalar(static_cast<double>(per_row.numel())));
        if (!out.device().is_privateuse1()) return host();
    }
    if (out.dtype() != out_dtype) out = cast_on_device(out, out_dtype);
    return out.device().is_privateuse1() ? out : host();
}

// (sigmoid(x) - t) / width, carried by the incoming gradient: the row form
// broadcasts it over the classes and the folded forms share it out.
Tensor multilabel_soft_margin_loss_backward_kernel(const Tensor& grad_output,
                                                   const Tensor& input, const Tensor& target,
                                                   int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"multilabel_soft_margin_loss_backward",
                                    sig::multilabel_soft_margin_loss_backward>::call(
            grad_output, input, target, reduction);
    };
    if (!loss_pair(input, target) || !loss_reduction(reduction) || input.dim() == 0 ||
        input.sizes().vec() != target.sizes().vec() || input.numel() == 0 ||
        !grad_output.device().is_privateuse1() || grad_output.dim() > kMaxAclDims ||
        has_negative_stride(grad_output)) {
        return host();
    }
    const int64_t width = input.size(-1);
    if (width == 0) return host();
    const DType carry = soft_loss_dtype(input.dtype());
    const Tensor x = compute_operand(input, carry);
    const Tensor t = compute_operand(target, carry);
    const Tensor grad = compute_operand(grad_output, carry);
    if (!x.device().is_privateuse1() || !t.device().is_privateuse1() ||
        !grad.device().is_privateuse1()) {
        return host();
    }
    Tensor g = x.sigmoid().sub(t).div(Scalar(static_cast<double>(width)));
    if (!g.device().is_privateuse1()) return host();
    g = reduction == 0 ? g.mul(grad.unsqueeze(-1)) : g.mul(grad);
    if (!g.device().is_privateuse1()) return host();
    if (reduction == 1) {
        const int64_t rows = input.numel() / width;
        g = g.div(Scalar(static_cast<double>(rows)));
        if (!g.device().is_privateuse1()) return host();
    }
    return g.dtype() == input.dtype() ? g : cast_on_device(g, input.dtype());
}

// The same carry for how a target lane moves the row answer, through the two
// log-sigmoid surfaces of the logit.
Tensor multilabel_soft_margin_loss_target_backward_kernel(const Tensor& grad_output,
                                                          const Tensor& input,
                                                          const Tensor& target,
                                                          int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"multilabel_soft_margin_loss_target_backward",
                                    sig::multilabel_soft_margin_loss_target_backward>::call(
            grad_output, input, target, reduction);
    };
    if (!loss_pair(input, target) || !loss_reduction(reduction) || input.dim() == 0 ||
        input.sizes().vec() != target.sizes().vec() || input.numel() == 0 ||
        !grad_output.device().is_privateuse1() || grad_output.dim() > kMaxAclDims ||
        has_negative_stride(grad_output)) {
        return host();
    }
    const int64_t width = input.size(-1);
    if (width == 0) return host();
    const DType carry = soft_loss_dtype(target.dtype());
    const Tensor x = compute_operand(input, carry);
    const Tensor grad = compute_operand(grad_output, carry);
    if (!x.device().is_privateuse1() || !grad.device().is_privateuse1()) return host();
    Tensor g = x.neg().log_sigmoid().sub(x.log_sigmoid()).div(Scalar(static_cast<double>(width)));
    if (!g.device().is_privateuse1()) return host();
    g = reduction == 0 ? g.mul(grad.unsqueeze(-1)) : g.mul(grad);
    if (!g.device().is_privateuse1()) return host();
    if (reduction == 1) {
        const int64_t rows = input.numel() / width;
        g = g.div(Scalar(static_cast<double>(rows)));
        if (!g.device().is_privateuse1()) return host();
    }
    return g.dtype() == target.dtype() ? g : cast_on_device(g, target.dtype());
}

// -- triplet margin -----------------------------------------------------------

// The distance of two rows over the trailing axis, offset by eps first.
Tensor row_distance(const Tensor& a, const Tensor& b, double p, double eps) {
    const Tensor diff = a.sub(b).add(Scalar(eps));
    if (!diff.device().is_privateuse1()) return Tensor();
    const std::vector<int64_t> axis{diff.dim() - 1};
    return diff.norm(axis, p, false);
}

// max(0, d(anchor, positive) - d(anchor, negative) + margin), where a swapping
// call also compares the positive against the negative and keeps the closer.
Tensor triplet_margin_loss_kernel(const Tensor& anchor, const Tensor& positive,
                                  const Tensor& negative, double margin, double p, double eps,
                                  bool swap, int64_t reduction) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"triplet_margin_loss", sig::triplet_margin_loss>::call(
            anchor, positive, negative, margin, p, eps, swap, reduction);
    };
    if (!loss_pair(anchor, positive) || !loss_pair(anchor, negative) ||
        !loss_reduction(reduction) || anchor.dim() == 0 ||
        anchor.dim() != positive.dim() || positive.dim() != negative.dim() ||
        anchor.numel() == 0) {
        return host();
    }
    const DType out_dtype = soft_loss_dtype(anchor.dtype());
    const Tensor a = compute_operand(anchor, out_dtype);
    const Tensor pos = compute_operand(positive, out_dtype);
    const Tensor neg = compute_operand(negative, out_dtype);
    if (!a.device().is_privateuse1() || !pos.device().is_privateuse1() ||
        !neg.device().is_privateuse1()) {
        return host();
    }
    const Tensor ap = row_distance(a, pos, p, eps);
    if (!ap.device().is_privateuse1()) return host();
    Tensor an = row_distance(a, neg, p, eps);
    if (!an.device().is_privateuse1()) return host();
    if (swap) {
        const Tensor pn = row_distance(pos, neg, p, eps);
        if (!pn.device().is_privateuse1()) return host();
        an = Tensor::minimum(an, pn);
        if (!an.device().is_privateuse1()) return host();
    }
    const Tensor shifted = ap.sub(an).add(Scalar(margin));
    if (!shifted.device().is_privateuse1()) return host();
    const Tensor loss = Tensor::where(shifted.lt(Scalar(0.0)), Scalar(0.0), shifted);
    if (!loss.device().is_privateuse1()) return host();
    Tensor out = loss;
    if (reduction != 0) {
        const Tensor total = loss.sum();
        if (!total.device().is_privateuse1()) return host();
        out = reduction == 2 ? total : total.div(Scalar(static_cast<double>(loss.numel())));
        if (!out.device().is_privateuse1()) return host();
    }
    // The per-row answers carry the widened type; only the folded forms answer
    // in the operand's own type.
    const DType result_dtype = reduction == 0 ? out_dtype : anchor.dtype();
    return out.dtype() == result_dtype ? out : cast_on_device(out, result_dtype);
}

// -- composed loss family ----------------------------------------------------

// A device tensor of the native floating type in the operand's own width; the
// elementwise loss compositions below stay on the device when this holds.
bool loss_native(const Tensor& t) {
    return t.device().is_privateuse1() && is_native_float(t.dtype()) &&
           t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

// Fold the elementwise loss through the chosen reduction: none keeps the plane,
// mean divides by the element count, sum keeps the total.
Tensor loss_reduce(const Tensor& x, int64_t reduction) {
    if (reduction == 0) return x;
    if (reduction == 1) return x.mean();
    if (reduction == 2) return x.sum();
    TP_THROW(ValueError, "Invalid reduction mode");
}

// The backward slope is scaled by the element count when the forward averaged.
Tensor scale_grad(const Tensor& g, int64_t reduction, int64_t numel) {
    if (reduction == 1) return g.div(Scalar(static_cast<double>(numel)));
    return g;
}

// d/dx |x - t| = sign(x - t); the mean shares the total by the element count.
Tensor l1_loss_backward_kernel(const Tensor& grad_output, const Tensor& input,
                               const Tensor& target, int64_t reduction) {
    auto host = [&] {
        return cpu_fallback::Kernel<"l1_loss_backward",
                                    sig::l1_loss_backward>::call(
            grad_output, input, target, reduction);
    };
    if (!loss_native(grad_output) || !loss_native(input) ||
        !loss_native(target) || input.dtype() != target.dtype() ||
        !loss_reduction(reduction)) {
        return host();
    }
    Tensor g = input.sub(target).sign().mul(grad_output);
    if (!g.device().is_privateuse1()) return host();
    Tensor out = scale_grad(g, reduction, input.numel());
    return out.device().is_privateuse1() ? out : host();
}

// d/dinput of the cross entropy is the negated target (probability space) or
// its negated exponent (log space), carried by the incoming gradient.
Tensor kl_div_backward_kernel(const Tensor& grad_output, const Tensor& input,
                              const Tensor& target, int64_t reduction,
                              bool log_target) {
    auto host = [&] {
        return cpu_fallback::Kernel<"kl_div_backward",
                                    sig::kl_div_backward>::call(
            grad_output, input, target, reduction, log_target);
    };
    if (!loss_native(grad_output) || !loss_native(input) ||
        !loss_native(target) || input.dtype() != target.dtype() ||
        !loss_reduction(reduction)) {
        return host();
    }
    Tensor g;
    if (!log_target) {
        Tensor nz = cast_on_device(target.ne(Scalar(0.0)), input.dtype());
        g = target.neg().mul(nz).mul(grad_output);
    } else {
        g = target.exp().neg().mul(grad_output);
    }
    if (!g.device().is_privateuse1()) return host();
    Tensor out = scale_grad(g, reduction, input.numel());
    return out.device().is_privateuse1() ? out : host();
}

// The active mask is whether the margin expression stays positive; the first
// operand receives the negated active target and the second its negation.
std::tuple<Tensor, Tensor> margin_ranking_loss_backward_kernel(
        const Tensor& grad_output, const Tensor& input1, const Tensor& input2,
        const Tensor& target, double margin, int64_t reduction) {
    auto host = [&] {
        return cpu_fallback::Kernel<"margin_ranking_loss_backward",
                                    sig::margin_ranking_loss_backward>::call(
            grad_output, input1, input2, target, margin, reduction);
    };
    if (!loss_native(grad_output) || !loss_native(input1) ||
        !loss_native(input2) || !loss_native(target) ||
        !loss_reduction(reduction)) {
        return host();
    }
    Tensor active = cast_on_device(
        input2.sub(input1).mul(target).add(Scalar(margin)).gt(Scalar(0.0)),
        input1.dtype());
    Tensor g = active.neg().mul(target).mul(grad_output);
    if (!g.device().is_privateuse1()) return host();
    g = scale_grad(g, reduction, input1.numel());
    if (!g.device().is_privateuse1()) return host();
    return std::make_tuple(g, g.neg());
}

// The slope is 1 on a positive lane, -active on a negative lane, and
// (1 - active) elsewhere; the mean shares the total by the count.
Tensor hinge_embedding_loss_backward_kernel(const Tensor& grad_output,
                                            const Tensor& input,
                                            const Tensor& target,
                                            double margin, int64_t reduction) {
    auto host = [&] {
        return cpu_fallback::Kernel<"hinge_embedding_loss_backward",
                                    sig::hinge_embedding_loss_backward>::call(
            grad_output, input, target, margin, reduction);
    };
    if (!loss_native(grad_output) || !loss_native(input) ||
        !loss_native(target) || !loss_reduction(reduction)) {
        return host();
    }
    Tensor ones = Tensor::ones_like(input);
    Tensor active = cast_on_device(
        input.neg().add(Scalar(margin)).gt(Scalar(0.0)), input.dtype());
    Tensor g = Tensor::where(
        target.eq(Scalar(1.0)), ones,
        Tensor::where(target.eq(Scalar(-1.0)), active.neg(), ones.sub(active)));
    g = g.mul(grad_output);
    if (!g.device().is_privateuse1()) return host();
    Tensor out = scale_grad(g, reduction, input.numel());
    return out.device().is_privateuse1() ? out : host();
}

// d/dx log(1 + exp(-t x)) = -t sigmoid(-t x), carried by the incoming
// gradient and shared by the element count when the forward averaged.
Tensor soft_margin_loss_backward_kernel(const Tensor& grad_output,
                                        const Tensor& input,
                                        const Tensor& target,
                                        int64_t reduction) {
    auto host = [&] {
        return cpu_fallback::Kernel<"soft_margin_loss_backward",
                                    sig::soft_margin_loss_backward>::call(
            grad_output, input, target, reduction);
    };
    if (!loss_native(grad_output) || !loss_native(input) ||
        !loss_native(target) || input.dtype() != target.dtype() ||
        !loss_reduction(reduction)) {
        return host();
    }
    Tensor g = target.neg()
                   .mul(input.mul(target).mul(Scalar(-1.0)).sigmoid())
                   .mul(grad_output);
    if (!g.device().is_privateuse1()) return host();
    Tensor out = scale_grad(g, reduction, input.numel());
    return out.device().is_privateuse1() ? out : host();
}

// -- multi_margin_loss --------------------------------------------------------

// The multiclass hinge loss keeps the target-class score of each row and sums
// the hinge over the other classes, scaled by the target-class weight.  The
// diagonal (the target class itself) is skipped by the walk.
bool multi_margin_shape(const Tensor& self, const Tensor& target,
                        const std::optional<Tensor>& weight,
                        int64_t& nframe, int64_t& dim) {
    const int64_t ndims = self.dim();
    if (ndims < 0 || ndims > 2) return false;
    if (ndims <= 1) {
        nframe = 1;
        dim = ndims == 0 ? 1 : self.size(0);
    } else {
        nframe = self.size(0);
        dim = self.size(1);
    }
    if (dim == 0) return false;
    if (!(target.dim() <= 1 && target.numel() == nframe)) return false;
    if (weight.has_value() && weight->defined()) {
        if (!(weight->dim() <= 1 && weight->numel() == dim)) return false;
    }
    return true;
}

bool multi_margin_native(const Tensor& self, const Tensor& target,
                         const std::optional<Tensor>& weight) {
    return self.device().is_privateuse1() && target.device().is_privateuse1() &&
           is_native_float(self.dtype()) && !has_negative_stride(self) &&
           !has_negative_stride(target) &&
           (target.dtype() == DType::Int64 || target.dtype() == DType::Int32) &&
           (!weight.has_value() || !weight->defined() ||
            (weight->device().is_privateuse1() && weight->dtype() == self.dtype() &&
             !has_negative_stride(*weight)));
}

Tensor multi_margin_loss_kernel(const Tensor& self, const Tensor& target,
                                const Scalar& p, const Scalar& margin,
                                const std::optional<Tensor>& weight,
                                int64_t reduction) {
    auto host = [&] {
        return cpu_fallback::Kernel<"multi_margin_loss", sig::multi_margin_loss>::call(
            self, target, p, margin, weight, reduction);
    };
    const int64_t pint = p.to<int64_t>();
    const double marg = margin.toDouble();
    const bool has_w = weight.has_value() && weight->defined();
    int64_t nframe = 0, dim = 0;
    if (pint != 1 && pint != 2) return host();
    if (reduction < 0 || reduction > 2) return host();
    if (!multi_margin_shape(self, target, weight, nframe, dim) ||
        !multi_margin_native(self, target, weight) || self.dim() > kMaxAclDims) {
        return host();
    }
    const bool per_row = reduction == 0 && target.dim() > 0;
    const int index = index_of(self.device());
    if (self.numel() == 0) {
        return per_row ? empty_on({nframe}, self.dtype(), index)
                       : empty_on({}, self.dtype(), index);
    }
    const Tensor x = self.reshape({nframe, dim});
    const Tensor t = target.reshape({nframe, 1});
    // z = margin - x[target] + x, broadcast over the classes.
    const Tensor z = x.gather(1, t).neg().add(x).add(Scalar(marg));
    const Tensor r = z.clamp_min(Scalar(0.0));
    Tensor rowsum = (pint == 1 ? r : r.mul(r)).sum(1);
    // Remove the hinge at the target class from the sum: the walk skips it.
    const double diag = pint == 1 ? (marg > 0 ? marg : 0.0)
                                  : (marg > 0 ? marg * marg : 0.0);
    rowsum = rowsum.sub(Scalar(diag));
    if (has_w) {
        const Tensor w = weight->reshape({dim});
        rowsum = rowsum.mul(w.gather(0, target.reshape({nframe})));
    }
    const Tensor loss = rowsum.div(Scalar(static_cast<double>(dim)));
    if (!loss.device().is_privateuse1()) return host();
    const Tensor out = reduction != 0 ? reduce_plane(loss, reduction)
                                      : (per_row ? loss : loss.squeeze());
    return out.device().is_privateuse1() ? out : host();
}

Tensor multi_margin_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                         const Tensor& target, const Scalar& p,
                                         const Scalar& margin,
                                         const std::optional<Tensor>& weight,
                                         int64_t reduction) {
    auto host = [&] {
        return cpu_fallback::Kernel<"multi_margin_loss_backward",
                                    sig::multi_margin_loss_backward>::call(
            grad_output, self, target, p, margin, weight, reduction);
    };
    const int64_t pint = p.to<int64_t>();
    const double marg = margin.toDouble();
    const bool has_w = weight.has_value() && weight->defined();
    int64_t nframe = 0, dim = 0;
    const bool per_row = reduction == 0 && target.dim() > 0;
    if (pint != 1 && pint != 2) return host();
    if (reduction < 0 || reduction > 2) return host();
    if (!multi_margin_shape(self, target, weight, nframe, dim) ||
        !multi_margin_native(self, target, weight) ||
        !grad_output.device().is_privateuse1() ||
        grad_output.dtype() != self.dtype() || self.dim() > kMaxAclDims) {
        return host();
    }
    if (!per_row && grad_output.numel() != 1) return host();
    if (per_row && grad_output.numel() != nframe) return host();
    if (self.numel() == 0) {
        return empty_on(self.sizes().vec(), self.dtype(), index_of(self.device()));
    }
    const double gg = reduction == 1 ? 1.0 / (static_cast<double>(nframe) * dim)
                                     : 1.0 / static_cast<double>(dim);
    const Tensor x = self.reshape({nframe, dim});
    const Tensor t = target.reshape({nframe, 1});
    const Tensor z = x.gather(1, t).neg().add(x).add(Scalar(marg));
    const Tensor r = z.clamp_min(Scalar(0.0));
    // The walk holds 1[z > 0] for p == 1 and 2 z for p == 2, scaled by the
    // shared divisor.
    Tensor h = pint == 1 ? r.sign().mul(Scalar(gg)) : r.mul(Scalar(2.0 * gg));
    Tensor wg;
    if (has_w) {
        const Tensor w = weight->reshape({dim});
        wg = w.gather(0, target.reshape({nframe}));
        h = h.mul(wg.unsqueeze(1));
    }
    // The diagonal derivative at the target class is a constant; withdraw it
    // from the row sum that the target position carries.
    const double dh = pint == 1 ? (marg > 0 ? gg : 0.0)
                                : 2.0 * gg * (marg > 0 ? marg : 0.0);
    const Tensor rowsum = h.sum(1);
    const Tensor rowsum_excl =
        has_w ? rowsum.sub(wg.mul(Scalar(dh))) : rowsum.sub(Scalar(dh));
    const Tensor vals = rowsum_excl.neg().unsqueeze(1);
    Tensor grad = h.scatter(1, t, vals).reshape(self.sizes().vec());
    if (!grad.device().is_privateuse1()) return host();
    if (reduction != 0 || grad_output.dim() == 0) {
        grad = grad.mul(grad_output.reshape({1}));
    } else {
        grad = grad.mul(grad_output.reshape({nframe, 1}));
    }
    return grad.device().is_privateuse1() ? grad : host();
}

// -- connectionist temporal classification ----------------------------------

namespace ops = tensorplay::tpx::ops;

const OpApi& ctc_loss_api() {
    static const OpApi api("aclnnCtcLoss");
    return api;
}

const OpApi& ctc_loss_backward_api() {
    static const OpApi api("aclnnCtcLossBackward");
    return api;
}

bool ctc_target_dtype_ok(DType dt) {
    return dt == DType::Int32 || dt == DType::Int64;
}

// The launch reads the sequence lengths as plain integers, so they are read
// back from wherever the caller placed them.
std::vector<int64_t> lengths_on_host(const Tensor& lengths) {
    Tensor host =
        lengths.device().is_privateuse1() ? lengths.to(Device(DeviceType::CPU)) : lengths;
    host = host.to(DType::Int64).contiguous();
    const int64_t* p = host.data_ptr<int64_t>();
    return std::vector<int64_t>(p, p + host.numel());
}

std::tuple<Tensor, Tensor> _ctc_loss_kernel(const Tensor& log_probs, const Tensor& targets,
                                            const Tensor& input_lengths,
                                            const Tensor& target_lengths, int64_t blank,
                                            bool zero_infinity) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_ctc_loss", sig::_ctc_loss>::call(
            log_probs, targets, input_lengths, target_lengths, blank, zero_infinity);
    };
    if (!log_probs.device().is_privateuse1() || !targets.device().is_privateuse1() ||
        log_probs.dtype() != DType::Float32 || !ctc_target_dtype_ok(targets.dtype()) ||
        (log_probs.dim() != 2 && log_probs.dim() != 3) ||
        (targets.dim() != 1 && targets.dim() != 2) ||
        has_negative_stride(log_probs) || has_negative_stride(targets) ||
        !ctc_loss_api().valid()) {
        return host();
    }
    const std::vector<int64_t> il = lengths_on_host(input_lengths);
    const std::vector<int64_t> tl = lengths_on_host(target_lengths);
    int64_t max_length = 0;
    for (int64_t v : tl) max_length = std::max(max_length, v);

    const int64_t T = log_probs.size(0);
    const int64_t batch = log_probs.dim() == 2 ? 1 : log_probs.size(1);
    const int64_t tail = 2 * max_length + 1;
    // The table is padded to a whole number of eight-element lanes.
    const int64_t tail_aligned = (tail + 7) / 8 * 8;
    const int index = index_of(log_probs.device());
    Tensor neg_log_likelihood =
        empty_on(log_probs.dim() == 2 ? std::vector<int64_t>{}
                                     : std::vector<int64_t>{batch},
                 DType::Float32, index);
    Tensor log_alpha = empty_on({batch, T, tail_aligned}, DType::Float32, index);

    AclArgs args;
    const AclTensorRef lr = args.tensor_format(log_probs, ACL_FORMAT_ND);
    const AclTensorRef tr = args.tensor_format(targets, ACL_FORMAT_ND);
    const AclIntArrayRef ilr = args.ints(il);
    const AclIntArrayRef tlr = args.ints(tl);
    const AclTensorRef nllr = args.tensor_format(neg_log_likelihood, ACL_FORMAT_ND);
    const AclTensorRef lar = args.tensor_format(log_alpha, ACL_FORMAT_ND);
    ctc_loss_api().run(index, lr, tr, ilr, tlr, blank, zero_infinity, nllr, lar);
    return {neg_log_likelihood, log_alpha};
}

// The public entry points reduce the raw per-sequence likelihood: mean divides
// by the (clamped) target length so an empty target contributes nothing, sum
// totals, and none leaves the raw values; impossible alignments stay +inf and
// zero_infinity clears them first.
Tensor ctc_loss_compose_impl(const Tensor& log_probs, const Tensor& targets,
                             const Tensor& input_lengths, const Tensor& target_lengths,
                             int64_t blank, int64_t reduction, bool zero_infinity) {
    const bool batched = log_probs.dim() == 3;
    Tensor lp = batched ? log_probs : ops::unsqueeze(log_probs, 1);
    Tensor res = std::get<0>(
        ops::_ctc_loss(lp, targets, input_lengths, target_lengths, blank, zero_infinity));
    if (zero_infinity) {
        Tensor unreachable = ops::eq(res, Scalar(std::numeric_limits<double>::infinity()));
        res = ops::where(unreachable,
                         tensorplay::detail::redispatch_zeros_like_function(
                             res, DType::Undefined, std::nullopt),
                         res);
    }
    if (reduction == 1) {
        Tensor lengths = target_lengths.to(res.device(), res.dtype());
        return ops::mean(ops::div(res, ops::clamp_min(lengths, Scalar(1))), DType::Undefined);
    }
    if (reduction == 2) return ops::sum(res, DType::Undefined);
    return batched ? res : ops::squeeze(res, 0);
}

Tensor ctc_loss_intlist_kernel(const Tensor& log_probs, const Tensor& targets,
                               const std::vector<int64_t>& input_lengths,
                               const std::vector<int64_t>& target_lengths, int64_t blank,
                               int64_t reduction, bool zero_infinity) {
    auto host = [&] {
        return cpu_fallback::Kernel<"ctc_loss.IntList", sig::ctc_loss__IntList>::call(
            log_probs, targets, input_lengths, target_lengths, blank, reduction,
            zero_infinity);
    };
    if (!log_probs.device().is_privateuse1() || !targets.device().is_privateuse1()) {
        return host();
    }
    const Device device = log_probs.device();
    Tensor il = Tensor::tensor(input_lengths, DType::Int64, Device(DeviceType::CPU)).to(device);
    Tensor tl = Tensor::tensor(target_lengths, DType::Int64, Device(DeviceType::CPU)).to(device);
    return ctc_loss_compose_impl(log_probs, targets, il, tl, blank, reduction, zero_infinity);
}

Tensor ctc_loss_tensor_kernel(const Tensor& log_probs, const Tensor& targets,
                              const Tensor& input_lengths, const Tensor& target_lengths,
                              int64_t blank, int64_t reduction, bool zero_infinity) {
    auto host = [&] {
        return cpu_fallback::Kernel<"ctc_loss.Tensor", sig::ctc_loss__Tensor>::call(
            log_probs, targets, input_lengths, target_lengths, blank, reduction,
            zero_infinity);
    };
    if (!log_probs.device().is_privateuse1() || !targets.device().is_privateuse1()) {
        return host();
    }
    return ctc_loss_compose_impl(log_probs, targets, input_lengths, target_lengths, blank,
                                 reduction, zero_infinity);
}

Tensor _ctc_loss_backward_kernel(const Tensor& grad_output, const Tensor& log_probs,
                                 const Tensor& targets, const Tensor& input_lengths,
                                 const Tensor& target_lengths, const Tensor& neg_log_likelihood,
                                 const Tensor& log_alpha, int64_t blank, bool zero_infinity) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_ctc_loss_backward", sig::_ctc_loss_backward>::call(
            grad_output, log_probs, targets, input_lengths, target_lengths,
            neg_log_likelihood, log_alpha, blank, zero_infinity);
    };
    if (!grad_output.device().is_privateuse1() || !log_probs.device().is_privateuse1() ||
        !targets.device().is_privateuse1() || !neg_log_likelihood.device().is_privateuse1() ||
        !log_alpha.device().is_privateuse1() || log_probs.dtype() != DType::Float32 ||
        grad_output.dtype() != DType::Float32 || neg_log_likelihood.dtype() != DType::Float32 ||
        log_alpha.dtype() != DType::Float32 || !ctc_target_dtype_ok(targets.dtype()) ||
        (log_probs.dim() != 2 && log_probs.dim() != 3) ||
        (targets.dim() != 1 && targets.dim() != 2) ||
        has_negative_stride(grad_output) || has_negative_stride(log_probs) ||
        has_negative_stride(targets) || has_negative_stride(neg_log_likelihood) ||
        has_negative_stride(log_alpha) || !ctc_loss_backward_api().valid()) {
        return host();
    }
    const std::vector<int64_t> il = lengths_on_host(input_lengths);
    const std::vector<int64_t> tl = lengths_on_host(target_lengths);
    const bool unbatched = log_probs.dim() == 2;
    const Tensor lp = unbatched ? ops::unsqueeze(log_probs, 1) : log_probs;
    const Tensor go = grad_output.dim() == 0 ? grad_output.reshape({1}) : grad_output;
    const Tensor nll =
        neg_log_likelihood.dim() == 0 ? neg_log_likelihood.reshape({1}) : neg_log_likelihood;
    const int index = index_of(log_probs.device());
    Tensor out = empty_on(lp.sizes().vec(), DType::Float32, index);
    AclArgs args;
    const AclTensorRef gor = args.tensor_format(go, ACL_FORMAT_ND);
    const AclTensorRef lpr = args.tensor_format(lp, ACL_FORMAT_ND);
    const AclTensorRef tr = args.tensor_format(targets, ACL_FORMAT_ND);
    const AclIntArrayRef ilr = args.ints(il);
    const AclIntArrayRef tlr = args.ints(tl);
    const AclTensorRef nllr = args.tensor_format(nll, ACL_FORMAT_ND);
    const AclTensorRef lar = args.tensor_format(log_alpha, ACL_FORMAT_ND);
    const AclTensorRef outr = args.tensor_format(out, ACL_FORMAT_ND);
    ctc_loss_backward_api().run(index, gor, lpr, tr, ilr, tlr, nllr, lar, blank, zero_infinity,
                                outr);
    return unbatched ? ops::squeeze(out, 1) : out;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPULossKernels) {
    m.impl("_ctc_loss", static_cast<sig::_ctc_loss*>(&_ctc_loss_kernel));
    m.impl("_ctc_loss_backward",
           static_cast<sig::_ctc_loss_backward*>(&_ctc_loss_backward_kernel));
    m.impl("_ctc_loss_backward.Tensor",
           static_cast<sig::_ctc_loss_backward__Tensor*>(&_ctc_loss_backward_kernel));
    m.impl("ctc_loss.IntList",
           static_cast<sig::ctc_loss__IntList*>(&ctc_loss_intlist_kernel));
    m.impl("ctc_loss.Tensor",
           static_cast<sig::ctc_loss__Tensor*>(&ctc_loss_tensor_kernel));
    m.impl("smooth_l1_loss", static_cast<sig::smooth_l1_loss*>(&smooth_l1_loss_kernel));
    m.impl("l1_loss", static_cast<sig::l1_loss*>(&l1_loss_kernel));
    m.impl("l1_loss_backward",
           static_cast<sig::l1_loss_backward*>(&l1_loss_backward_kernel));
    m.impl("kl_div", static_cast<sig::kl_div*>(&kl_div_kernel));
    m.impl("kl_div_backward",
           static_cast<sig::kl_div_backward*>(&kl_div_backward_kernel));
    m.impl("margin_ranking_loss", static_cast<sig::margin_ranking_loss*>(&margin_ranking_loss_kernel));
    m.impl("margin_ranking_loss_backward",
           static_cast<sig::margin_ranking_loss_backward*>(
               &margin_ranking_loss_backward_kernel));
    m.impl("hinge_embedding_loss", static_cast<sig::hinge_embedding_loss*>(&hinge_embedding_loss_kernel));
    m.impl("hinge_embedding_loss_backward",
           static_cast<sig::hinge_embedding_loss_backward*>(
               &hinge_embedding_loss_backward_kernel));
    m.impl("soft_margin_loss", static_cast<sig::soft_margin_loss*>(&soft_margin_loss_kernel));
    m.impl("soft_margin_loss_backward",
           static_cast<sig::soft_margin_loss_backward*>(
               &soft_margin_loss_backward_kernel));
    m.impl("multi_margin_loss",
           static_cast<sig::multi_margin_loss*>(&multi_margin_loss_kernel));
    m.impl("multi_margin_loss_backward",
           static_cast<sig::multi_margin_loss_backward*>(
               &multi_margin_loss_backward_kernel));
    m.impl("huber_loss", static_cast<sig::huber_loss*>(&huber_loss_kernel));
    m.impl("huber_loss_backward", static_cast<sig::huber_loss_backward*>(&huber_loss_backward_kernel));
    m.impl("cosine_embedding_loss",
           static_cast<sig::cosine_embedding_loss*>(&cosine_embedding_loss_kernel));
    m.impl("cosine_embedding_loss_backward",
           static_cast<sig::cosine_embedding_loss_backward*>(
               &cosine_embedding_loss_backward_kernel));
    m.impl("poisson_nll_loss",
           static_cast<sig::poisson_nll_loss*>(&poisson_nll_loss_kernel));
    m.impl("poisson_nll_loss_backward",
           static_cast<sig::poisson_nll_loss_backward*>(&poisson_nll_loss_backward_kernel));
    m.impl("multilabel_soft_margin_loss",
           static_cast<sig::multilabel_soft_margin_loss*>(&multilabel_soft_margin_loss_kernel));
    m.impl("multilabel_soft_margin_loss_backward",
           static_cast<sig::multilabel_soft_margin_loss_backward*>(
               &multilabel_soft_margin_loss_backward_kernel));
    m.impl("multilabel_soft_margin_loss_target_backward",
           static_cast<sig::multilabel_soft_margin_loss_target_backward*>(
               &multilabel_soft_margin_loss_target_backward_kernel));
    m.impl("triplet_margin_loss",
           static_cast<sig::triplet_margin_loss*>(&triplet_margin_loss_kernel));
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
