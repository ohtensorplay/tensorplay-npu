// Normalization and loss operators: RMSNorm, LayerNorm and the negative
// log-likelihood forward/backward pair behind cross entropy, through the
// Ascend operator library.
//
// The composite front ends (``rms_norm``, ``nll_loss``) keep a device kernel
// of their own so inference never drops to the host; under autograd the
// composite implementation runs instead and reaches the fused primitives
// below, whose derivatives the generated autograd layer knows.

#include <cstdint>
#include <mutex>
#include <optional>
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

// Product of a shape's entries.
int64_t product(const std::vector<int64_t>& shape) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
}

// The trailing dimensions a normalized shape names must be exactly the
// trailing dimensions of the input.
bool trailing_shape_matches(const Tensor& input, const std::vector<int64_t>& normalized) {
    if (normalized.empty() || static_cast<int64_t>(normalized.size()) > input.dim()) return false;
    const int64_t offset = input.dim() - static_cast<int64_t>(normalized.size());
    for (size_t i = 0; i < normalized.size(); ++i) {
        if (input.sizes()[static_cast<size_t>(offset) + i] != normalized[i]) return false;
    }
    return true;
}

bool native_float_on_device(const Tensor& t) {
    return t.device().is_privateuse1() && is_native_float(t.dtype()) && t.dim() <= kMaxAclDims &&
           !has_negative_stride(t);
}

// Align an optional normalization parameter (gamma/beta) to ``target_dtype``
// and contiguity on device so AMP mixed-precision (e.g. bf16/fp16 input with
// fp32 weight/bias) never falls back to CPU.
std::optional<Tensor> align_norm_param(const std::optional<Tensor>& opt, DType target_dtype) {
    if (!opt.has_value() || !opt->defined()) return std::nullopt;
    Tensor t = opt->dtype() == target_dtype ? *opt : cast_on_device(*opt, target_dtype);
    if (!t.is_contiguous()) t = contiguous_on_device(t);
    return t;
}

Tensor ensure_contiguous_dtype(const Tensor& t, DType target_dtype) {
    Tensor out = t.dtype() == target_dtype ? t : cast_on_device(t, target_dtype);
    return out.is_contiguous() ? out : contiguous_on_device(out);
}

// ``t`` filled with one scalar value; used where an operator requires an
// operand the front end left out (an all-ones gamma for weightless RMSNorm).
Tensor full_on(const std::vector<int64_t>& shape, DType dtype, int index, const Scalar& value) {
    Tensor out = empty_on(shape, dtype, index);
    if (out.numel() == 0) return out;
    static const OpApi fill("aclnnInplaceFillScalar");
    TP_CHECK(fill.valid(), "aclnnInplaceFillScalar is missing from the operator library");
    AclArgs args;
    const AclTensorRef self = args.tensor(out);
    fill.run(index, self, args.scalar(value, dtype));
    return out;
}

// An all-ones vector of ``width`` handed to operators that require the
// operand the front end omitted.  The tensor is constant, so one copy per
// width/type/device is reused instead of filling it on every call; the slot
// is deliberately leaked so its storage outlives the runtime teardown.
Tensor ones_on(int64_t width, DType dtype, int index) {
    static std::mutex mutex;
    static Tensor* slot = new Tensor();
    static int64_t cached_width = -1;
    static int cached_device = -1;
    static DType cached_dtype = DType::Undefined;
    std::lock_guard<std::mutex> lock(mutex);
    if (slot->defined() && cached_width == width && cached_device == index &&
        cached_dtype == dtype) {
        return *slot;
    }
    *slot = width == 0 ? empty_on({0}, dtype, index)
                       : full_on({width}, dtype, index, Scalar(1.0));
    cached_width = width;
    cached_device = index;
    cached_dtype = dtype;
    return *slot;
}

// The default epsilon the composite front end uses when none is given: the
// machine epsilon of the type the normalization computes in.
double default_eps(DType dtype) {
    return dtype == DType::Float64 ? 2.220446049250313e-16 : 1.1920928955078125e-07;
}

const OpApi& rms_norm_api() {
    static const OpApi api("aclnnRmsNorm");
    return api;
}

const OpApi& rms_norm_grad_api() {
    static const OpApi api("aclnnRmsNormGrad");
    return api;
}

// Flatten the normalized dimensions of a contiguous tensor into one axis.
Tensor flatten_trailing(const Tensor& x, int64_t count) {
    const int64_t prefix = x.dim() - count;
    std::vector<int64_t> flat;
    flat.reserve(static_cast<size_t>(prefix) + 1);
    for (int64_t i = 0; i < prefix; ++i) flat.push_back(x.sizes()[static_cast<size_t>(i)]);
    if (count == 1) {
        flat.push_back(x.sizes()[static_cast<size_t>(x.dim() - 1)]);
    } else {
        std::vector<int64_t> tail;
        tail.reserve(static_cast<size_t>(count));
        for (int64_t i = prefix; i < x.dim(); ++i)
            tail.push_back(x.sizes()[static_cast<size_t>(i)]);
        flat.push_back(product(tail));
    }
    return x.view(flat);
}

// RMSNorm over the trailing ``count`` dimensions; returns the normalized
// tensor and the reciprocal RMS, with the trailing dimensions read as ones.
std::tuple<Tensor, Tensor> rms_norm_impl(const Tensor& input, const std::vector<int64_t>& shape,
                                         const std::optional<Tensor>& weight,
                                         std::optional<double> eps) {
    const int64_t count = static_cast<int64_t>(shape.size());
    TP_CHECK(trailing_shape_matches(input, shape), "rms_norm: the normalized shape is not a "
                                                   "trailing shape of the input");
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    const Tensor xf = flatten_trailing(x, count);
    const int64_t width = xf.sizes()[static_cast<size_t>(xf.dim() - 1)];

    Tensor gamma;
    if (weight.has_value() && weight->defined()) {
        const Tensor& w = *weight;
        TP_CHECK(w.numel() == width, "rms_norm: weight size must match the normalized width");
        Tensor wc = w.dtype() == dtype ? w : cast_on_device(w, dtype);
        gamma = wc.is_contiguous() ? wc : contiguous_on_device(wc);
        gamma = gamma.view({width});
    } else {
        gamma = ones_on(width, dtype, index);
    }

    std::vector<int64_t> rstd_shape;
    rstd_shape.reserve(static_cast<size_t>(input.dim()));
    for (int64_t i = 0; i < input.dim() - count; ++i)
        rstd_shape.push_back(input.sizes()[static_cast<size_t>(i)]);
    for (int64_t i = 0; i < count; ++i) rstd_shape.push_back(1);

    Tensor yf = empty_on(xf.sizes().vec(), dtype, index);
    std::vector<int64_t> rstd_flat_shape = xf.sizes().vec();
    rstd_flat_shape.back() = 1;
    // The operator keeps the reciprocal RMS in float32 for reduced-precision
    // inputs.
    Tensor rstd_flat = empty_on(rstd_flat_shape, DType::Float32, index);
    if (yf.numel() != 0) {
        AclArgs args;
        const AclTensorRef xr = args.tensor(xf);
        const AclTensorRef gr = args.tensor(gamma);
        const AclTensorRef yr = args.tensor(yf);
        const AclTensorRef rr = args.tensor(rstd_flat);
        rms_norm_api().run(index, xr, gr, eps.value_or(default_eps(dtype)), yr, rr);
    }
    return {yf.view(input.sizes().vec()), rstd_flat.view(rstd_shape)};
}

Tensor rms_norm_kernel(const Tensor& input, const std::vector<int64_t>& shape,
                       const std::optional<Tensor>& weight, std::optional<double> eps) {
    bool native = native_float_on_device(input) &&
                  input.numel() > 0 && trailing_shape_matches(input, shape) &&
                  rms_norm_api().valid();
    if (native && weight.has_value() && weight->defined()) {
        native = native_float_on_device(*weight) && weight->numel() == product(shape);
    }
    if (!native) {
        return cpu_fallback::Kernel<"rms_norm", sig::rms_norm>::call(input, shape, weight, eps);
    }
    return std::get<0>(rms_norm_impl(input, shape, weight, eps));
}

std::tuple<Tensor, Tensor> fused_rms_norm_kernel(const Tensor& input,
                                                 const std::vector<int64_t>& shape,
                                                 const std::optional<Tensor>& weight,
                                                 std::optional<double> eps) {
    bool native = native_float_on_device(input) &&
                  input.numel() > 0 && trailing_shape_matches(input, shape) &&
                  rms_norm_api().valid();
    if (native && weight.has_value() && weight->defined()) {
        native = native_float_on_device(*weight) && weight->numel() == product(shape);
    }
    if (!native) {
        return cpu_fallback::Kernel<"_fused_rms_norm", sig::_fused_rms_norm>::call(
            input, shape, weight, eps);
    }
    return rms_norm_impl(input, shape, weight, eps);
}

std::tuple<Tensor, Tensor> fused_rms_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::vector<int64_t>& shape,
    const Tensor& rstd, const std::optional<Tensor>& weight, const std::vector<bool>& mask) {
    const bool want_x = mask.size() > 0 && mask[0];
    const bool want_w = mask.size() > 1 && mask[1];
    const bool native = native_float_on_device(input) &&
                        input.numel() > 0 && native_float_on_device(grad_out) &&
                        native_float_on_device(rstd) &&
                        (!weight.has_value() || !weight->defined() ||
                         native_float_on_device(*weight)) &&
                        trailing_shape_matches(input, shape) &&
                        rms_norm_grad_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"_fused_rms_norm_backward",
                                    sig::_fused_rms_norm_backward>::call(
            grad_out, input, shape, rstd, weight, mask);
    }
    const int64_t count = static_cast<int64_t>(shape.size());
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    const Tensor xf = flatten_trailing(x, count);
    const int64_t width = xf.sizes()[static_cast<size_t>(xf.dim() - 1)];
    const Tensor dy = ensure_contiguous_dtype(grad_out, dtype);
    const Tensor dyf = flatten_trailing(dy, count);

    Tensor gamma;
    std::vector<int64_t> normalized;
    normalized.reserve(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i)
        normalized.push_back(input.sizes()[static_cast<size_t>(input.dim() - count + i)]);
    if (weight.has_value() && weight->defined()) {
        const Tensor& w = *weight;
        Tensor wc = w.dtype() == dtype ? w : cast_on_device(w, dtype);
        gamma = wc.is_contiguous() ? wc : contiguous_on_device(wc);
        gamma = gamma.view({width});
    } else {
        gamma = ones_on(width, dtype, index);
    }

    std::vector<int64_t> rstd_flat_shape = xf.sizes().vec();
    rstd_flat_shape.back() = 1;
    const Tensor rstd_flat =
        ensure_contiguous_dtype(rstd, DType::Float32).view(rstd_flat_shape);
    Tensor dxf = empty_on(xf.sizes().vec(), dtype, index);
    // CANN aclnnRmsNormGrad always accumulates dgamma in Float32 regardless of
    // input precision (FP16/BF16/FP32).
    Tensor dwf = empty_on({width}, DType::Float32, index);
    if (dxf.numel() != 0) {
        AclArgs args;
        const AclTensorRef dyr = args.tensor(dyf);
        const AclTensorRef xr = args.tensor(xf);
        const AclTensorRef rr = args.tensor(rstd_flat);
        const AclTensorRef gr = args.tensor(gamma);
        const AclTensorRef dxr = args.tensor(dxf);
        const AclTensorRef dwr = args.tensor(dwf);
        rms_norm_grad_api().run(index, dyr, xr, rr, gr, dxr, dwr);
    }
    Tensor grad_input = want_x ? dxf.view(input.sizes().vec()) : Tensor();
    Tensor grad_weight;
    if (want_w && weight.has_value() && weight->defined()) {
        Tensor gw = dwf.view(normalized);
        grad_weight = gw.dtype() == weight->dtype() ? gw : cast_on_device(gw, weight->dtype());
    }
    return {grad_input, grad_weight};
}

const OpApi& layer_norm_api() {
    static const OpApi api("aclnnLayerNorm");
    return api;
}

const OpApi& layer_norm_backward_api() {
    static const OpApi api("aclnnLayerNormBackward");
    return api;
}

std::tuple<Tensor, Tensor, Tensor> layer_norm_impl(const Tensor& input,
                                                   const std::vector<int64_t>& shape,
                                                   const std::optional<Tensor>& weight,
                                                   const std::optional<Tensor>& bias, double eps) {
    const int64_t count = static_cast<int64_t>(shape.size());
    TP_CHECK(trailing_shape_matches(input, shape), "layer_norm: the normalized shape is not a "
                                                   "trailing shape of the input");
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);

    std::vector<int64_t> stats_shape;
    stats_shape.reserve(static_cast<size_t>(input.dim()));
    for (int64_t i = 0; i < input.dim() - count; ++i)
        stats_shape.push_back(input.sizes()[static_cast<size_t>(i)]);
    for (int64_t i = 0; i < count; ++i) stats_shape.push_back(1);

    Tensor y = empty_on(input.sizes().vec(), dtype, index);
    // The mean and reciprocal standard deviation stay in float32 for
    // reduced-precision inputs.
    Tensor mean = empty_on(stats_shape, DType::Float32, index);
    Tensor rstd = empty_on(stats_shape, DType::Float32, index);
    if (x.numel() != 0) {
        std::optional<Tensor> w = align_norm_param(weight, dtype);
        std::optional<Tensor> b = align_norm_param(bias, dtype);
        AclArgs args;
        const AclTensorRef xr = args.tensor(x);
        const AclIntArrayRef sr = args.ints(shape);
        const AclMaybeTensorRef wr = args.maybe_tensor(w);
        const AclMaybeTensorRef br = args.maybe_tensor(b);
        const AclTensorRef yr = args.tensor(y);
        const AclTensorRef mr = args.tensor(mean);
        const AclTensorRef rr = args.tensor(rstd);
        layer_norm_api().run(index, xr, sr, wr, br, eps, yr, mr, rr);
    }
    return {y, mean, rstd};
}

std::tuple<Tensor, Tensor, Tensor> layer_norm_kernel(const Tensor& input,
                                                    const std::vector<int64_t>& normalized_shape,
                                                    const std::optional<Tensor>& weight,
                                                    const std::optional<Tensor>& bias, double eps) {
    bool native = native_float_on_device(input) &&
                  trailing_shape_matches(input, normalized_shape) &&
                  layer_norm_api().valid();
    if (native && weight.has_value() && weight->defined()) {
        native = native_float_on_device(*weight) && weight->sizes().vec() == normalized_shape;
    }
    if (native && bias.has_value() && bias->defined()) {
        native = native_float_on_device(*bias) && bias->sizes().vec() == normalized_shape;
    }
    if (!native) {
        return cpu_fallback::Kernel<"native_layer_norm", sig::native_layer_norm>::call(
            input, normalized_shape, weight, bias, eps);
    }
    return layer_norm_impl(input, normalized_shape, weight, bias, eps);
}

// The plain spelling keeps only the normalized output; the statistics the
// fused entry also produces are dropped.
Tensor layer_norm_plain_kernel(const Tensor& input,
                               const std::vector<int64_t>& normalized_shape,
                               const std::optional<Tensor>& weight,
                               const std::optional<Tensor>& bias, double eps) {
    bool native = native_float_on_device(input) &&
                  trailing_shape_matches(input, normalized_shape) &&
                  layer_norm_api().valid();
    if (native && weight.has_value() && weight->defined()) {
        native = native_float_on_device(*weight) && weight->sizes().vec() == normalized_shape;
    }
    if (native && bias.has_value() && bias->defined()) {
        native = native_float_on_device(*bias) && bias->sizes().vec() == normalized_shape;
    }
    if (!native) {
        return cpu_fallback::Kernel<"layer_norm", sig::layer_norm>::call(
            input, normalized_shape, weight, bias, eps);
    }
    return std::get<0>(layer_norm_impl(input, normalized_shape, weight, bias, eps));
}

std::tuple<Tensor, Tensor, Tensor> layer_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::vector<int64_t>& normalized_shape,
    const Tensor& mean, const Tensor& rstd, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const std::vector<bool>& mask) {
    const bool want_x = mask.size() > 0 && mask[0];
    const bool want_w = mask.size() > 1 && mask[1];
    const bool want_b = mask.size() > 2 && mask[2];
    const bool native = native_float_on_device(input) &&
                        native_float_on_device(grad_out) &&
                        native_float_on_device(mean) &&
                        native_float_on_device(rstd) &&
                        (!weight.has_value() || !weight->defined() ||
                         native_float_on_device(*weight)) &&
                        (!bias.has_value() || !bias->defined() ||
                         native_float_on_device(*bias)) &&
                        trailing_shape_matches(input, normalized_shape) &&
                        layer_norm_backward_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"native_layer_norm_backward",
                                    sig::native_layer_norm_backward>::call(
            grad_out, input, normalized_shape, mean, rstd, weight, bias, mask);
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    const Tensor dy = ensure_contiguous_dtype(grad_out, dtype);

    Tensor dx = empty_on(input.sizes().vec(), dtype, index);
    Tensor dw = empty_on(normalized_shape, dtype, index);
    Tensor db = empty_on(normalized_shape, dtype, index);
    std::optional<Tensor> w = align_norm_param(weight, dtype);
    std::optional<Tensor> b = align_norm_param(bias, dtype);
    if (dx.numel() == 0) {
        if (dw.numel() > 0) dw.zero_();
        if (db.numel() > 0) db.zero_();
    } else {
        const Tensor mc = ensure_contiguous_dtype(mean, DType::Float32);
        const Tensor rc = ensure_contiguous_dtype(rstd, DType::Float32);
        AclArgs args;
        const AclTensorRef dyr = args.tensor(dy);
        const AclTensorRef xr = args.tensor(x);
        const AclIntArrayRef sr = args.ints(normalized_shape);
        const AclTensorRef mr = args.tensor(mc);
        const AclTensorRef rr = args.tensor(rc);
        const AclMaybeTensorRef wr = args.maybe_tensor(w);
        const AclMaybeTensorRef br = args.maybe_tensor(b);
        const AclBoolArrayRef or_ = args.bools(mask);
        const AclTensorRef dxr = args.tensor(dx);
        const AclTensorRef dwr = args.tensor(dw);
        const AclTensorRef dbr = args.tensor(db);
        layer_norm_backward_api().run(index, dyr, xr, sr, mr, rr, wr, br, or_, dxr, dwr, dbr);
    }
    Tensor gx = want_x ? (dx.dtype() == grad_out.dtype() ? dx : cast_on_device(dx, grad_out.dtype()))
                       : Tensor();
    Tensor gw;
    if (want_w) {
        gw = (weight.has_value() && weight->defined() && dw.dtype() != weight->dtype())
                 ? cast_on_device(dw, weight->dtype())
                 : dw;
    }
    Tensor gb;
    if (want_b) {
        gb = (bias.has_value() && bias->defined() && db.dtype() != bias->dtype())
                 ? cast_on_device(db, bias->dtype())
                 : db;
    }
    return {gx, gw, gb};
}

// The public gradient entry point carries no statistics, so the forward pass
// that produced them is rerun for the pair the fused backward reads.  Its
// normalized output is discarded.
std::tuple<Tensor, Tensor, Tensor> layer_norm_public_backward_kernel(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& normalized_shape, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, double eps) {
    bool native = native_float_on_device(input) &&
                  input.numel() > 0 && native_float_on_device(grad_output) &&
                  trailing_shape_matches(input, normalized_shape) &&
                  layer_norm_api().valid() && layer_norm_backward_api().valid();
    if (native && weight.has_value() && weight->defined()) {
        native = native_float_on_device(*weight) && weight->sizes().vec() == normalized_shape;
    }
    if (native && bias.has_value() && bias->defined()) {
        native = native_float_on_device(*bias) && bias->sizes().vec() == normalized_shape;
    }
    if (!native) {
        return cpu_fallback::Kernel<"layer_norm_backward", sig::layer_norm_backward>::call(
            grad_output, input, normalized_shape, weight, bias, eps);
    }
    const auto stats = layer_norm_impl(input, normalized_shape, weight, bias, eps);
    const std::vector<bool> mask = {true, weight.has_value() && weight->defined(),
                                    bias.has_value() && bias->defined()};
    return layer_norm_backward_kernel(grad_output, input, normalized_shape, std::get<1>(stats),
                                      std::get<2>(stats), weight, bias, mask);
}

// -- group normalization -----------------------------------------------------

const OpApi& group_norm_api() {
    static const OpApi api("aclnnGroupNorm");
    return api;
}

const OpApi& group_norm_backward_api() {
    static const OpApi api("aclnnGroupNormBackward");
    return api;
}

// The channel axis splits into ``group`` equal runs, each normalized over
// its own spatial extent; one statistic pair per (batch, group).  Accepts
// non-contiguous inputs and mixed-precision AMP parameters (e.g. bf16/fp16
// input with fp32 weight/bias) by aligning operands on device.
bool group_norm_operands(const Tensor& input, const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias, int64_t N, int64_t C, int64_t HxW,
                         int64_t group) {
    if (!native_float_on_device(input) || input.dim() < 2) return false;
    if (N <= 0 || C <= 0 || HxW <= 0 || group <= 0 || C % group != 0) return false;
    if (input.sizes()[0] != N || input.sizes()[1] != C) return false;
    std::vector<int64_t> spatial;
    for (int64_t i = 2; i < input.dim(); ++i) spatial.push_back(input.sizes()[static_cast<size_t>(i)]);
    if (product(spatial) != HxW) return false;
    for (const std::optional<Tensor>& option : {weight, bias}) {
        if (!option.has_value() || !option->defined()) continue;
        if (!native_float_on_device(*option) || product(option->sizes().vec()) != C) {
            return false;
        }
    }
    return true;
}

std::tuple<Tensor, Tensor, Tensor> group_norm_impl(const Tensor& input,
                                                   const std::optional<Tensor>& weight,
                                                   const std::optional<Tensor>& bias, int64_t N,
                                                   int64_t C, int64_t HxW, int64_t group,
                                                   double eps) {
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    std::optional<Tensor> w = align_norm_param(weight, dtype);
    std::optional<Tensor> b = align_norm_param(bias, dtype);
    if (w.has_value() && w->dim() != 1) w = w->view({C});
    if (b.has_value() && b->dim() != 1) b = b->view({C});
    Tensor y = empty_on(x.sizes().vec(), dtype, index);
    Tensor mean = empty_on({N, group}, dtype, index);
    Tensor rstd = empty_on({N, group}, dtype, index);
    if (y.numel() != 0) {
        AclArgs args;
        const AclTensorRef xr = args.tensor(x);
        const AclMaybeTensorRef wr = args.maybe_tensor(w);
        const AclMaybeTensorRef br = args.maybe_tensor(b);
        const AclTensorRef yr = args.tensor(y);
        const AclTensorRef mr = args.tensor(mean);
        const AclTensorRef rr = args.tensor(rstd);
        group_norm_api().run(index, xr, wr, br, N, C, HxW, group, eps, yr, mr, rr);
    }
    return {y, mean, rstd};
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_kernel(const Tensor& input,
                                                     const std::optional<Tensor>& weight,
                                                     const std::optional<Tensor>& bias, int64_t N,
                                                     int64_t C, int64_t HxW, int64_t group,
                                                     double eps) {
    const bool native = group_norm_operands(input, weight, bias, N, C, HxW, group) &&
                        group_norm_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"native_group_norm", sig::native_group_norm>::call(
            input, weight, bias, N, C, HxW, group, eps);
    }
    return group_norm_impl(input, weight, bias, N, C, HxW, group, eps);
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const Tensor& mean, const Tensor& rstd,
    const std::optional<Tensor>& weight, int64_t N, int64_t C, int64_t HxW, int64_t group,
    const std::vector<bool>& mask) {
    const bool want_x = mask.size() > 0 && mask[0];
    const bool want_w = mask.size() > 1 && mask[1];
    const bool want_b = mask.size() > 2 && mask[2];
    const bool native = group_norm_operands(input, weight, std::nullopt, N, C, HxW, group) &&
                        native_float_on_device(grad_out) &&
                        mean.defined() && native_float_on_device(mean) &&
                        rstd.defined() && native_float_on_device(rstd) &&
                        group_norm_backward_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"native_group_norm_backward",
                                    sig::native_group_norm_backward>::call(
            grad_out, input, mean, rstd, weight, N, C, HxW, group, mask);
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    const Tensor dy = ensure_contiguous_dtype(grad_out, dtype);
    const Tensor m = ensure_contiguous_dtype(mean, dtype);
    const Tensor r = ensure_contiguous_dtype(rstd, dtype);
    std::optional<Tensor> w = align_norm_param(weight, dtype);
    if (w.has_value() && w->dim() != 1) w = w->view({C});
    Tensor dx = want_x ? empty_on(x.sizes().vec(), dtype, index) : Tensor();
    Tensor dw = want_w ? empty_on({C}, dtype, index) : Tensor();
    Tensor db = want_b ? empty_on({C}, dtype, index) : Tensor();
    if ((want_x && dx.numel() == 0) || (want_w && dw.numel() == 0) ||
        (want_b && db.numel() == 0)) {
        return {dx, dw, db};
    }
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef mr = args.tensor(m);
    const AclTensorRef rr = args.tensor(r);
    const AclMaybeTensorRef wr = args.maybe_tensor(w);
    const AclBoolArrayRef or_ = args.bools(mask);
    const AclMaybeTensorRef dxr = args.maybe_tensor(dx);
    const AclMaybeTensorRef dwr = args.maybe_tensor(dw);
    const AclMaybeTensorRef dbr = args.maybe_tensor(db);
    group_norm_backward_api().run(index, dyr, xr, mr, rr, wr, N, C, HxW, group, or_, dxr, dwr, dbr);
    if (want_x && dx.dtype() != grad_out.dtype()) {
        dx = cast_on_device(dx, grad_out.dtype());
    }
    const DType param_dt = (weight.has_value() && weight->defined()) ? weight->dtype() : dtype;
    if (want_w && dw.dtype() != param_dt) {
        dw = cast_on_device(dw, param_dt);
    }
    if (want_b && db.dtype() != param_dt) {
        db = cast_on_device(db, param_dt);
    }
    return {dx, dw, db};
}

// Bounded forward->backward cache for public ``group_norm`` so
// ``group_norm_backward`` reuses (mean, rstd) instead of rerunning forward
// aclnnGroupNorm on every backward step.
struct GroupNormSavedStats {
    const void* input_impl = nullptr;
    const void* input_data = nullptr;
    uint32_t input_version = 0;
    int64_t num_groups = 0;
    double eps = 0.0;
    Tensor mean;
    Tensor rstd;
};

struct GroupNormStatsCache {
    static constexpr size_t kCap = 32;
    std::mutex mu;
    GroupNormSavedStats entries[kCap];
    size_t cursor = 0;

    void save(const Tensor& input, int64_t num_groups, double eps,
              const Tensor& mean, const Tensor& rstd) {
        if (!input.requires_grad()) return;
        std::lock_guard<std::mutex> lock(mu);
        GroupNormSavedStats& e = entries[cursor % kCap];
        cursor = (cursor + 1) % kCap;
        e.input_impl = input.unsafeGetTensorImpl().get();
        e.input_data = bytes_of(input);
        e.input_version = input._version();
        e.num_groups = num_groups;
        e.eps = eps;
        e.mean = mean;
        e.rstd = rstd;
    }

    bool pop(const Tensor& input, int64_t num_groups, double eps,
             Tensor& mean_out, Tensor& rstd_out) {
        const void* impl = input.unsafeGetTensorImpl().get();
        const void* data = bytes_of(input);
        const uint32_t ver = input._version();
        std::lock_guard<std::mutex> lock(mu);
        for (size_t i = 0; i < kCap; ++i) {
            GroupNormSavedStats& e = entries[i];
            if (e.input_impl == impl && e.input_data == data && e.input_version == ver &&
                e.num_groups == num_groups && e.eps == eps && e.mean.defined() &&
                e.rstd.defined()) {
                mean_out = std::move(e.mean);
                rstd_out = std::move(e.rstd);
                e.input_impl = nullptr;
                return true;
            }
        }
        return false;
    }
};

GroupNormStatsCache& group_norm_stats_cache() {
    static GroupNormStatsCache* cache = new GroupNormStatsCache();
    return *cache;
}

// The public group-normalization entry point: one partition of the channel
// axis, delegated to the fused normalization above; every other case keeps
// the host composite so behavior does not diverge by shape.
Tensor group_norm_kernel(const Tensor& input, int64_t num_groups, const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias, double eps) {
    const bool native = native_float_on_device(input) && input.dim() >= 2 &&
                        group_norm_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"group_norm", sig::group_norm>::call(input, num_groups, weight,
                                                                         bias, eps);
    }
    const int64_t N = input.sizes()[0];
    const int64_t C = input.sizes()[1];
    std::vector<int64_t> spatial;
    for (int64_t i = 2; i < input.dim(); ++i) spatial.push_back(input.sizes()[static_cast<size_t>(i)]);
    const int64_t HxW = product(spatial);
    if (!group_norm_operands(input, weight, bias, N, C, HxW, num_groups)) {
        return cpu_fallback::Kernel<"group_norm", sig::group_norm>::call(input, num_groups, weight,
                                                                         bias, eps);
    }
    auto res = group_norm_impl(input, weight, bias, N, C, HxW, num_groups, eps);
    group_norm_stats_cache().save(input, num_groups, eps, std::get<1>(res), std::get<2>(res));
    return std::get<0>(res);
}

// The public gradient entry point: reuses cached forward (mean, rstd) when
// available, else recomputes them once on device.
std::tuple<Tensor, Tensor, Tensor> group_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input, int64_t num_groups,
    const std::optional<Tensor>& weight, const std::optional<Tensor>& bias, double eps) {
    const bool native = native_float_on_device(input) && input.dim() >= 2 &&
                        native_float_on_device(grad_output) && group_norm_api().valid() &&
                        group_norm_backward_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"group_norm_backward", sig::group_norm_backward>::call(
            grad_output, input, num_groups, weight, bias, eps);
    }
    const int64_t N = input.sizes()[0];
    const int64_t C = input.sizes()[1];
    std::vector<int64_t> spatial;
    for (int64_t i = 2; i < input.dim(); ++i) spatial.push_back(input.sizes()[static_cast<size_t>(i)]);
    const int64_t HxW = product(spatial);
    if (!group_norm_operands(input, weight, bias, N, C, HxW, num_groups)) {
        return cpu_fallback::Kernel<"group_norm_backward", sig::group_norm_backward>::call(
            grad_output, input, num_groups, weight, bias, eps);
    }
    Tensor mean, rstd;
    if (!group_norm_stats_cache().pop(input, num_groups, eps, mean, rstd)) {
        auto stats = group_norm_impl(input, weight, bias, N, C, HxW, num_groups, eps);
        mean = std::move(std::get<1>(stats));
        rstd = std::move(std::get<2>(stats));
    }
    const std::vector<bool> mask = {true, weight.has_value() && weight->defined(),
                                    bias.has_value() && bias->defined()};
    auto grads = native_group_norm_backward_kernel(grad_output, input, mean, rstd, weight, N, C,
                                                   HxW, num_groups, mask);
    if (bias.has_value() && bias->defined() && std::get<2>(grads).defined() &&
        std::get<2>(grads).dtype() != bias->dtype()) {
        std::get<2>(grads) = cast_on_device(std::get<2>(grads), bias->dtype());
    }
    return grads;
}

// -- instance normalization ---------------------------------------------------

// Per-instance statistics are the per-channel statistics of the grouped
// form: one group per channel makes the two definitions coincide.  Calling
// with running statistics would have to update them, which the fused
// operator does not do, so that case stays on the host.
Tensor instance_norm_kernel(const Tensor& input, const std::optional<Tensor>& weight,
                            const std::optional<Tensor>& bias,
                            const std::optional<Tensor>& running_mean,
                            const std::optional<Tensor>& running_var, bool use_input_stats,
                            double momentum, double eps) {
    const bool has_running = (running_mean.has_value() && running_mean->defined()) ||
                             (running_var.has_value() && running_var->defined());
    int64_t N = 0;
    int64_t C = 0;
    int64_t HxW = 0;
    if (native_float_on_device(input) && input.dim() >= 3) {
        N = input.sizes()[0];
        C = input.sizes()[1];
        std::vector<int64_t> spatial;
        for (int64_t i = 2; i < input.dim(); ++i) {
            spatial.push_back(input.sizes()[static_cast<size_t>(i)]);
        }
        HxW = product(spatial);
    }
    const bool native = use_input_stats && !has_running && N > 0 && C > 0 && HxW > 0 &&
                        N * C > 1 && group_norm_operands(input, weight, bias, N, C, HxW, C) &&
                        group_norm_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"instance_norm", sig::instance_norm>::call(
            input, weight, bias, running_mean, running_var, use_input_stats, momentum, eps);
    }
    return std::get<0>(group_norm_impl(input, weight, bias, N, C, HxW, C, eps));
}

// The gradient follows the same coincidence: the per-instance statistics are
// recomputed from the input, one channel group each.
std::tuple<Tensor, Tensor, Tensor> instance_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias, const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var, bool use_input_stats, double eps) {
    const bool has_running = (running_mean.has_value() && running_mean->defined()) ||
                             (running_var.has_value() && running_var->defined());
    int64_t N = 0;
    int64_t C = 0;
    int64_t HxW = 0;
    if (native_float_on_device(input) && input.dim() >= 3 &&
        native_float_on_device(grad_output)) {
        N = input.sizes()[0];
        C = input.sizes()[1];
        std::vector<int64_t> spatial;
        for (int64_t i = 2; i < input.dim(); ++i) {
            spatial.push_back(input.sizes()[static_cast<size_t>(i)]);
        }
        HxW = product(spatial);
    }
    const bool native = use_input_stats && !has_running && N > 0 && C > 0 && HxW > 0 &&
                        N * C > 1 &&
                        group_norm_operands(input, weight, bias, N, C, HxW, C) &&
                        group_norm_api().valid() && group_norm_backward_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"instance_norm_backward",
                                    sig::instance_norm_backward>::call(
            grad_output, input, weight, bias, running_mean, running_var, use_input_stats, eps);
    }
    const auto stats = group_norm_impl(input, weight, std::nullopt, N, C, HxW, C, eps);
    const std::vector<bool> mask = {true, weight.has_value() && weight->defined(),
                                    bias.has_value() && bias->defined()};
    auto grads = native_group_norm_backward_kernel(grad_output, input, std::get<1>(stats),
                                                   std::get<2>(stats), weight, N, C, HxW, C, mask);
    if (bias.has_value() && bias->defined() && std::get<2>(grads).defined() &&
        std::get<2>(grads).dtype() != bias->dtype()) {
        std::get<2>(grads) = cast_on_device(std::get<2>(grads), bias->dtype());
    }
    return grads;
}

// -- batch normalization -----------------------------------------------------

const OpApi& batch_norm_api() {
    static const OpApi api("aclnnBatchNorm");
    return api;
}

// Reduced-precision inputs keep their statistics in float32.
DType batch_norm_stats_dtype(DType input) {
    return input == DType::Float16 || input == DType::BFloat16 ? DType::Float32 : input;
}

// Channel-first float operands with per-channel parameters (same dtype as
// input OR Float32 for AMP mixed-precision); evaluation needs the running
// statistics, training updates them in-place.
bool batch_norm_param_dtype_ok(DType param_dt, DType input_dt) {
    if (param_dt == input_dt) return true;
    return (input_dt == DType::Float16 || input_dt == DType::BFloat16) &&
           param_dt == DType::Float32;
}

bool batch_norm_operands(const Tensor& input, const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias,
                         const std::optional<Tensor>& running_mean,
                         const std::optional<Tensor>& running_var, bool training) {
    if (!native_float_on_device(input)) return false;
    if (input.dim() != 4 && input.dim() != 5) return false;
    if (input.numel() == 0) return false;
    const int64_t channels = input.sizes()[1];
    for (const std::optional<Tensor>& option : {weight, bias}) {
        if (!option.has_value() || !option->defined()) continue;
        if (!native_float_on_device(*option) ||
            !batch_norm_param_dtype_ok(option->dtype(), input.dtype()) ||
            option->dim() != 1 || option->sizes()[0] != channels) {
            return false;
        }
    }
    const bool has_mean = running_mean.has_value() && running_mean->defined();
    const bool has_var = running_var.has_value() && running_var->defined();
    if (has_mean != has_var) return false;
    if (!training && !has_mean) return false;
    for (const std::optional<Tensor>& option : {running_mean, running_var}) {
        if (!option.has_value() || !option->defined()) continue;
        if (!native_float_on_device(*option) ||
            !batch_norm_param_dtype_ok(option->dtype(), input.dtype()) ||
            !option->is_contiguous() || option->dim() != 1 || option->sizes()[0] != channels) {
            return false;
        }
    }
    return batch_norm_api().valid();
}

// One launch; ``save_*`` carry the batch statistics in training and are
// unused in evaluation.
std::tuple<Tensor, Tensor, Tensor> batch_norm_launch(const Tensor& input,
                                                     const std::optional<Tensor>& weight,
                                                     const std::optional<Tensor>& bias,
                                                     const std::optional<Tensor>& running_mean,
                                                     const std::optional<Tensor>& running_var,
                                                     bool training, double momentum,
                                                     double eps) {
    const int index = index_of(input.device());
    const int64_t channels = input.sizes()[1];
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    const DType stats = batch_norm_stats_dtype(x.dtype());
    std::optional<Tensor> w = weight;
    std::optional<Tensor> b = bias;
    if (w.has_value() && w->defined() && !w->is_contiguous()) w = contiguous_on_device(*w);
    if (b.has_value() && b->defined() && !b->is_contiguous()) b = contiguous_on_device(*b);
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    Tensor save_mean = empty_on({channels}, stats, index);
    Tensor save_invstd = empty_on({channels}, stats, index);
    AclArgs args;
    const aclFormat fmt = x.dim() == 4 ? ACL_FORMAT_NCHW
                          : (x.dim() == 5 ? ACL_FORMAT_NCDHW : ACL_FORMAT_ND);
    // The fused normalization kernel serves the channel-first layout; the
    // statistics are plain rank-1 vectors and keep the default layout.
    const AclTensorRef xr = args.tensor_format(x, fmt);
    const AclMaybeTensorRef wr = args.maybe_tensor(w);
    const AclMaybeTensorRef br = args.maybe_tensor(b);
    const AclMaybeTensorRef mr = args.maybe_tensor(running_mean);
    const AclMaybeTensorRef vr = args.maybe_tensor(running_var);
    const AclTensorRef orr = args.tensor_format(out, fmt);
    const AclTensorRef smr = args.tensor(save_mean);
    const AclTensorRef sir = args.tensor(save_invstd);
    batch_norm_api().run(index, xr, wr, br, mr, vr, training, momentum, eps, orr, smr, sir);
    return {out, save_mean, save_invstd};
}

// The inference pass normalizes with the stored running statistics through
// basic device arithmetic: shift, scale by the folded inverse deviation, then
// apply the affine parameters.  The statistics reshape to one value per
// channel so the elementwise passes broadcast over the sample axes.
Tensor batch_norm_eval_kernel(const Tensor& input, const std::optional<Tensor>& weight,
                              const std::optional<Tensor>& bias,
                              const Tensor& running_mean, const Tensor& running_var,
                              double eps) {
    const int index = index_of(input.device());
    const int64_t channels = input.sizes()[1];
    const DType dt = input.dtype();
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    const Tensor rm = ensure_contiguous_dtype(running_mean, dt);
    const Tensor rv = ensure_contiguous_dtype(running_var, dt);
    static const OpApi adds("aclnnAdds");
    static const OpApi rsqrt("aclnnRsqrt");
    static const OpApi sub("aclnnSub");
    static const OpApi mul("aclnnInplaceMul");
    static const OpApi add("aclnnInplaceAdd");
    std::vector<int64_t> stat_shape(x.dim(), 1);
    stat_shape[1] = channels;
    Tensor shifted = empty_on({channels}, dt, index);
    Tensor invstd = empty_on({channels}, dt, index);
    {
        AclArgs args;
        const AclTensorRef vr = args.tensor(rv);
        const AclScalarRef epsr = args.scalar(eps, dt);
        const AclScalarRef oner = args.scalar(1.0, dt);
        const AclTensorRef outr = args.tensor(shifted);
        adds.run(index, vr, epsr, oner, outr);
    }
    {
        AclArgs args;
        const AclTensorRef sr = args.tensor(shifted);
        const AclTensorRef ir = args.tensor(invstd);
        rsqrt.run(index, sr, ir);
    }
    Tensor out = empty_on(x.sizes().vec(), dt, index);
    const Tensor mean = rm.reshape(stat_shape);
    const Tensor gain = invstd.reshape(stat_shape);
    {
        AclArgs args;
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef mr = args.tensor(mean);
        const AclScalarRef oner = args.scalar(1.0, dt);
        const AclTensorRef outr = args.tensor(out);
        sub.run(index, xr, mr, oner, outr);
    }
    {
        AclArgs args;
        const AclTensorRef xr = args.tensor(out);
        const AclTensorRef gr = args.tensor(gain);
        mul.run(index, xr, gr);
    }
    if (weight.has_value() && weight->defined()) {
        const Tensor w = ensure_contiguous_dtype(*weight, dt).reshape(stat_shape);
        AclArgs args;
        const AclTensorRef xr = args.tensor(out);
        const AclTensorRef wr = args.tensor(w);
        mul.run(index, xr, wr);
    }
    if (bias.has_value() && bias->defined()) {
        const Tensor bt = ensure_contiguous_dtype(*bias, dt).reshape(stat_shape);
        AclArgs args;
        const AclTensorRef xr = args.tensor(out);
        const AclTensorRef br = args.tensor(bt);
        const AclScalarRef oner = args.scalar(1.0, dt);
        add.run(index, xr, br, oner);
    }
    return out;
}

std::optional<Tensor> batch_norm_eval(const Tensor& input, const std::optional<Tensor>& weight,
                                      const std::optional<Tensor>& bias,
                                      const std::optional<Tensor>& running_mean,
                                      const std::optional<Tensor>& running_var, double eps) {
    static const OpApi elemt("aclnnBatchNormElemt");
    if (!elemt.valid()) return std::nullopt;
    return batch_norm_eval_kernel(input, weight, bias, *running_mean, *running_var, eps);
}

std::tuple<Tensor, Tensor, Tensor> batch_norm_native_kernel(
    const Tensor& input, const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    bool training, double momentum, double eps) {
    if (!batch_norm_operands(input, weight, bias, running_mean, running_var, training)) {
        return cpu_fallback::Kernel<"native_batch_norm", sig::native_batch_norm>::call(
            input, weight, bias, running_mean, running_var, training, momentum, eps);
    }
    const int index = index_of(input.device());
    if (!training) {
        try {
            auto answers = batch_norm_launch(input, weight, bias, running_mean, running_var,
                                             training, momentum, eps);
            const DType stats = batch_norm_stats_dtype(input.dtype());
            answers = {std::move(std::get<0>(answers)), empty_on({0}, stats, index),
                       empty_on({0}, stats, index)};
            return answers;
        } catch (...) {
            // The fused inference kernel is unavailable on this toolkit; the
            // elementwise decomposition below answers with basic launches.
        }
        if (auto out = batch_norm_eval(input, weight, bias, running_mean, running_var, eps)) {
            const DType stats = batch_norm_stats_dtype(input.dtype());
            return {*out, empty_on({0}, stats, index), empty_on({0}, stats, index)};
        }
        return cpu_fallback::Kernel<"native_batch_norm", sig::native_batch_norm>::call(
            input, weight, bias, running_mean, running_var, training, momentum, eps);
    }
    auto answers = batch_norm_launch(input, weight, bias, running_mean, running_var, training,
                                     momentum, eps);
    // Evaluation reports no saved statistics; the running values are the
    // whole of the normalization state.
    if (!training) {
        const DType stats = batch_norm_stats_dtype(input.dtype());
        std::get<1>(answers) = empty_on({0}, stats, index);
        std::get<2>(answers) = empty_on({0}, stats, index);
    }
    return answers;
}

// Cache the (save_mean, save_invstd) computed during training batch_norm
// forward so stateless batch_norm_backward skips re-running aclnnBatchNorm.
struct BnForwardStatsEntry {
    const void* in_ptr = nullptr;
    std::vector<int64_t> in_shape;
    DType dtype = DType::Float32;
    double eps = 0.0;
    Tensor save_mean;
    Tensor save_invstd;
};

constexpr size_t kBnStatsCacheCap = 64;
thread_local std::vector<BnForwardStatsEntry> t_bn_stats_cache;

void bn_stats_cache_put(const Tensor& input, double eps,
                        const Tensor& save_mean, const Tensor& save_invstd) {
    const void* ptr = input.data_ptr();
    for (auto& e : t_bn_stats_cache) {
        if (e.in_ptr == ptr) {
            e.in_shape = input.sizes().vec();
            e.dtype = input.dtype();
            e.eps = eps;
            e.save_mean = save_mean;
            e.save_invstd = save_invstd;
            return;
        }
    }
    if (t_bn_stats_cache.size() >= kBnStatsCacheCap) {
        t_bn_stats_cache.erase(t_bn_stats_cache.begin());
    }
    t_bn_stats_cache.push_back(
        {ptr, input.sizes().vec(), input.dtype(), eps, save_mean, save_invstd});
}

bool bn_stats_cache_take(const Tensor& input, double eps,
                         Tensor& out_mean, Tensor& out_invstd) {
    const void* ptr = input.data_ptr();
    for (size_t i = t_bn_stats_cache.size(); i > 0; --i) {
        auto& e = t_bn_stats_cache[i - 1];
        if (e.in_ptr == ptr && e.dtype == input.dtype() && e.eps == eps &&
            e.in_shape == input.sizes().vec()) {
            out_mean = std::move(e.save_mean);
            out_invstd = std::move(e.save_invstd);
            t_bn_stats_cache.erase(t_bn_stats_cache.begin() + static_cast<ptrdiff_t>(i - 1));
            return true;
        }
    }
    return false;
}

Tensor batch_norm_kernel(const Tensor& input, const std::optional<Tensor>& weight,
                         const std::optional<Tensor>& bias,
                         const std::optional<Tensor>& running_mean,
                         const std::optional<Tensor>& running_var, bool training, double momentum,
                         double eps) {
    if (!batch_norm_operands(input, weight, bias, running_mean, running_var, training)) {
        return cpu_fallback::Kernel<"batch_norm", sig::batch_norm>::call(
            input, weight, bias, running_mean, running_var, training, momentum, eps);
    }
    if (!training) {
        try {
            return std::get<0>(batch_norm_launch(input, weight, bias, running_mean, running_var,
                                                 training, momentum, eps));
        } catch (...) {
            // The fused inference kernel is unavailable on this toolkit; the
            // elementwise decomposition below answers with basic launches.
        }
        if (auto out = batch_norm_eval(input, weight, bias, running_mean, running_var, eps)) {
            return *out;
        }
        return cpu_fallback::Kernel<"batch_norm", sig::batch_norm>::call(
            input, weight, bias, running_mean, running_var, training, momentum, eps);
    }
    auto [out, save_mean, save_invstd] =
        batch_norm_launch(input, weight, bias, running_mean, running_var, training, momentum, eps);
    bn_stats_cache_put(input, eps, save_mean, save_invstd);
    return out;
}

// -- batch normalization, training surface -----------------------------------

const OpApi& batch_norm_stats_api() {
    static const OpApi api("aclnnBatchNormStats");
    return api;
}

const OpApi& batch_norm_elemt_api() {
    static const OpApi api("aclnnBatchNormElemt");
    return api;
}

const OpApi& batch_norm_gather_api() {
    static const OpApi api("aclnnBatchNormGatherStatsWithCounts");
    return api;
}

const OpApi& batch_norm_backward_api() {
    static const OpApi api("aclnnBatchNormBackward");
    return api;
}

// A per-channel vector on the given device: one dimension, one entry per
// channel.
bool channel_vector(const std::optional<Tensor>& option, int64_t channels, DType dtype,
                    const Device& device) {
    return option.has_value() && option->defined() && native_float_on_device(*option) &&
           option->device() == device && option->dtype() == dtype &&
           option->is_contiguous() && option->dim() == 1 && option->sizes()[0] == channels;
}

// The batch statistics of a channel-first input: one mean and one reciprocal
// standard deviation per channel, always accumulated in float32.
std::tuple<Tensor, Tensor> batch_norm_stats_kernel(const Tensor& input, double eps) {
    const bool native = native_float_on_device(input) && input.is_contiguous() &&
                        input.dim() >= 2 && input.dim() <= kMaxAclDims && input.numel() > 0 &&
                        batch_norm_stats_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"batch_norm_stats", sig::batch_norm_stats>::call(input, eps);
    }
    const int index = index_of(input.device());
    const int64_t channels = input.sizes()[1];
    Tensor mean = empty_on({channels}, DType::Float32, index);
    Tensor invstd = empty_on({channels}, DType::Float32, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(input);
    const AclTensorRef mr = args.tensor(mean);
    const AclTensorRef ir = args.tensor(invstd);
    batch_norm_stats_api().run(index, xr, eps, mr, ir);
    return {mean, invstd};
}

// Normalizing with statistics the caller already holds; ``invstd`` is the
// reciprocal standard deviation that already folds the epsilon in.
Tensor batch_norm_elemt_kernel(const Tensor& input, const std::optional<Tensor>& weight,
                               const std::optional<Tensor>& bias, const Tensor& mean,
                               const Tensor& invstd, double eps) {
    bool native = native_float_on_device(input) && input.is_contiguous() && input.dim() >= 2 &&
                  input.dim() <= kMaxAclDims && input.numel() > 0;
    int64_t channels = 0;
    const DType stats = batch_norm_stats_dtype(input.dtype());
    if (native) {
        channels = input.sizes()[1];
        const Device device = input.device();
        native = channel_vector(std::optional<Tensor>(mean), channels, stats, device) &&
                 channel_vector(std::optional<Tensor>(invstd), channels, stats, device) &&
                 (!weight.has_value() || !weight->defined() ||
                  channel_vector(weight, channels, input.dtype(), device)) &&
                 (!bias.has_value() || !bias->defined() ||
                  channel_vector(bias, channels, input.dtype(), device)) &&
                 batch_norm_elemt_api().valid();
    }
    if (!native) {
        return cpu_fallback::Kernel<"batch_norm_elemt", sig::batch_norm_elemt>::call(
            input, weight, bias, mean, invstd, eps);
    }
    const int index = index_of(input.device());
    Tensor out = empty_on(input.sizes().vec(), input.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(input);
    const AclMaybeTensorRef wr = args.maybe_tensor(weight);
    const AclMaybeTensorRef br = args.maybe_tensor(bias);
    const AclTensorRef mr = args.tensor(mean);
    const AclTensorRef ir = args.tensor(invstd);
    const AclTensorRef orr = args.tensor(out);
    batch_norm_elemt_api().run(index, xr, wr, br, mr, ir, eps, orr);
    return out;
}

// Combining per-rank statistics into one set of batch statistics, weighting
// each rank by the element count it contributed.
std::tuple<Tensor, Tensor> batch_norm_gather_stats_kernel(
    const Tensor& input, const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    double momentum, double eps, const Tensor& counts) {
    bool native = native_float_on_device(input) && input.is_contiguous() && input.dim() >= 2 &&
                  input.dim() <= kMaxAclDims && input.numel() > 0 &&
                  native_float_on_device(mean) && native_float_on_device(invstd) &&
                  mean.is_contiguous() && invstd.is_contiguous() && mean.dim() == 2 &&
                  invstd.sizes() == mean.sizes() && counts.device() == input.device() &&
                  counts.numel() >= mean.sizes()[0];
    int64_t channels = 0;
    if (native) {
        channels = input.sizes()[1];
        const Device device = input.device();
        native = mean.device() == device && invstd.device() == device &&
                 mean.sizes()[1] == channels && mean.dtype() == invstd.dtype() &&
                 (!running_mean.has_value() || !running_mean->defined() ||
                  channel_vector(running_mean, channels, input.dtype(), device)) &&
                 (!running_var.has_value() || !running_var->defined() ||
                  channel_vector(running_var, channels, input.dtype(), device)) &&
                 batch_norm_gather_api().valid();
    }
    if (!native) {
        return cpu_fallback::Kernel<"batch_norm_gather_stats_with_counts",
                                    sig::batch_norm_gather_stats_with_counts>::call(
            input, mean, invstd, running_mean, running_var, momentum, eps, counts);
    }
    const int index = index_of(input.device());
    const DType stats = batch_norm_stats_dtype(mean.dtype());
    // The launch reads the counts as floating point, whatever form the caller
    // kept them in.
    const Tensor counts_f = cast_on_device(counts, DType::Float32);
    const Tensor counts_c = counts_f.is_contiguous() ? counts_f : contiguous_on_device(counts_f);
    Tensor mean_all = empty_on({channels}, stats, index);
    Tensor invstd_all = empty_on({channels}, stats, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(input);
    const AclTensorRef mr = args.tensor(mean);
    const AclTensorRef ir = args.tensor(invstd);
    const AclMaybeTensorRef rmr = args.maybe_tensor(running_mean);
    const AclMaybeTensorRef rvr = args.maybe_tensor(running_var);
    const AclTensorRef cr = args.tensor(counts_c);
    const AclTensorRef mar = args.tensor(mean_all);
    const AclTensorRef iar = args.tensor(invstd_all);
    batch_norm_gather_api().run(index, xr, mr, ir, rmr, rvr, momentum, eps, cr, mar, iar);
    return {mean_all, invstd_all};
}

// The backward pass of the batch normalization: the input gradient uses the
// saved batch statistics in training and the running ones in evaluation,
// while the parameter gradients only exist in training.
std::tuple<Tensor, Tensor, Tensor> native_batch_norm_backward_kernel(
    const Tensor& grad_out, const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    const std::optional<Tensor>& save_mean, const std::optional<Tensor>& save_invstd,
    bool train, double eps, const std::vector<bool>& output_mask) {
    bool native = native_float_on_device(input) &&
                  native_float_on_device(grad_out) &&
                  input.dim() >= 2 && input.dim() <= kMaxAclDims &&
                  input.numel() > 0 && output_mask.size() == 3;
    int64_t channels = 0;
    const DType stats = batch_norm_stats_dtype(input.dtype());
    if (native) {
        channels = input.sizes()[1];
        const Device device = input.device();
        auto bn_vec_ok = [&](const std::optional<Tensor>& opt) {
            return !opt.has_value() || !opt->defined() ||
                   (native_float_on_device(*opt) && opt->device() == device &&
                    batch_norm_param_dtype_ok(opt->dtype(), input.dtype()) &&
                    opt->dim() == 1 && opt->sizes()[0] == channels);
        };
        native = bn_vec_ok(weight) && bn_vec_ok(running_mean) && bn_vec_ok(running_var);
        // Training reads the statistics the forward saved; evaluation works
        // from the running values instead.
        if (native && train) {
            native = channel_vector(save_mean, channels, stats, device) &&
                     channel_vector(save_invstd, channels, stats, device);
        }
        native = native && batch_norm_backward_api().valid();
    }
    if (!native) {
        return cpu_fallback::Kernel<"native_batch_norm_backward",
                                    sig::native_batch_norm_backward>::call(
            grad_out, input, weight, running_mean, running_var, save_mean, save_invstd, train,
            eps, output_mask);
    }
    const int index = index_of(input.device());
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    const Tensor dy = ensure_contiguous_dtype(grad_out, x.dtype());
    const DType param_dt = (weight.has_value() && weight->defined())
                               ? weight->dtype()
                               : stats;
    std::optional<Tensor> w = weight;
    std::optional<Tensor> rm = running_mean;
    std::optional<Tensor> rv = running_var;
    if (w.has_value() && w->defined() && !w->is_contiguous()) w = contiguous_on_device(*w);
    if (rm.has_value() && rm->defined() && !rm->is_contiguous()) rm = contiguous_on_device(*rm);
    if (rv.has_value() && rv->defined() && !rv->is_contiguous()) rv = contiguous_on_device(*rv);
    Tensor grad_input = empty_on(x.sizes().vec(), x.dtype(), index);
    Tensor grad_weight = empty_on({channels}, param_dt, index);
    Tensor grad_bias = empty_on({channels}, param_dt, index);
    AclArgs args;
    const aclFormat fmt = x.dim() == 4 ? ACL_FORMAT_NCHW
                          : (x.dim() == 5 ? ACL_FORMAT_NCDHW : ACL_FORMAT_ND);
    const AclTensorRef gr = args.tensor_format(dy, fmt);
    const AclTensorRef ir = args.tensor_format(x, fmt);
    const AclMaybeTensorRef wr = args.maybe_tensor(w);
    const AclMaybeTensorRef rmr = args.maybe_tensor(rm);
    const AclMaybeTensorRef rvr = args.maybe_tensor(rv);
    const AclMaybeTensorRef smr = args.maybe_tensor(save_mean);
    const AclMaybeTensorRef sir = args.maybe_tensor(save_invstd);
    const AclBoolArrayRef maskr = args.bools(output_mask);
    const AclTensorRef dxr = args.tensor_format(grad_input, fmt);
    const AclTensorRef dwr = args.tensor(grad_weight);
    const AclTensorRef dbr = args.tensor(grad_bias);
    batch_norm_backward_api().run(index, gr, ir, wr, rmr, rvr, smr, sir, train, eps, maskr, dxr,
                                  dwr, dbr);
    if (output_mask[0] && grad_input.dtype() != grad_out.dtype()) {
        grad_input = cast_on_device(grad_input, grad_out.dtype());
    }
    return {output_mask[0] ? grad_input : Tensor(), output_mask[1] ? grad_weight : Tensor(),
            output_mask[2] ? grad_bias : Tensor()};
}

// -- batch normalization, the stateless gradient ------------------------------

// The gradient surface that does not receive the saved statistics: in training
// the batch statistics are recomputed, in evaluation the running values are the
// normalization state.  Both go through the same device entry point the
// distributed surface uses.
std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_kernel(
    const Tensor& grad_output, const Tensor& input, const std::optional<Tensor>& weight,
    const std::optional<Tensor>& running_mean, const std::optional<Tensor>& running_var,
    bool training, double eps) {
    const bool has_weight = weight.has_value() && weight->defined();
    const bool native =
        batch_norm_operands(input, weight, std::nullopt, running_mean, running_var, training) &&
        native_float_on_device(grad_output) &&
        grad_output.sizes() == input.sizes();
    if (!native) {
        return cpu_fallback::Kernel<"batch_norm_backward", sig::batch_norm_backward>::call(
            grad_output, input, weight, running_mean, running_var, training, eps);
    }
    const std::vector<bool> mask = {true, has_weight, has_weight};
    if (!training) {
        return native_batch_norm_backward_kernel(grad_output, input, weight, running_mean,
                                                 running_var, std::nullopt, std::nullopt, false,
                                                 eps, mask);
    }
    Tensor save_mean;
    Tensor save_invstd;
    if (!bn_stats_cache_take(input, eps, save_mean, save_invstd)) {
        // Cache miss: recompute batch statistics from the forward operator so
        // their convention matches what aclnnBatchNormBackward expects.
        auto stats = batch_norm_launch(input, weight, std::nullopt, std::nullopt, std::nullopt,
                                       true, /*momentum=*/0.0, eps);
        save_mean = std::move(std::get<1>(stats));
        save_invstd = std::move(std::get<2>(stats));
    }
    return native_batch_norm_backward_kernel(grad_output, input, weight, std::nullopt,
                                             std::nullopt, save_mean, save_invstd, true, eps, mask);
}

// -- batch normalization, distributed backward -------------------------------

const OpApi& batch_norm_reduce_backward_api() {
    static const OpApi api("aclnnBatchNormReduceBackward");
    return api;
}

const OpApi& batch_norm_elemt_backward_api() {
    static const OpApi api("aclnnBatchNormElemtBackward");
    return api;
}

// The channel reductions the distributed backward pass needs: the sums of the
// gradient and of the gradient times the centred input, which also yield the
// parameter gradients.  Each result is produced only when its mask bit is
// set, and an unrequested result stays undefined.
std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_backward_reduce_kernel(
    const Tensor& grad_out, const Tensor& input, const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& weight, bool input_g, bool weight_g, bool bias_g) {
    bool native = native_float_on_device(input) && input.is_contiguous() &&
                  native_float_on_device(grad_out) && grad_out.dtype() == input.dtype() &&
                  grad_out.is_contiguous() && grad_out.sizes() == input.sizes() &&
                  input.dim() >= 2 && input.dim() <= kMaxAclDims && input.numel() > 0;
    int64_t channels = 0;
    const DType stats = batch_norm_stats_dtype(input.dtype());
    if (native) {
        channels = input.sizes()[1];
        const Device device = input.device();
        native = channel_vector(std::optional<Tensor>(mean), channels, stats, device) &&
                 channel_vector(std::optional<Tensor>(invstd), channels, stats, device) &&
                 (!weight.has_value() || !weight->defined() ||
                  channel_vector(weight, channels, input.dtype(), device)) &&
                 batch_norm_reduce_backward_api().valid();
    }
    if (!native) {
        return cpu_fallback::Kernel<"batch_norm_backward_reduce",
                                    sig::batch_norm_backward_reduce>::call(
            grad_out, input, mean, invstd, weight, input_g, weight_g, bias_g);
    }
    const int index = index_of(input.device());
    const Tensor sum_dy = input_g ? empty_on({channels}, stats, index) : Tensor();
    const Tensor sum_dy_xmu = input_g ? empty_on({channels}, stats, index) : Tensor();
    const Tensor grad_weight = weight_g ? empty_on({channels}, input.dtype(), index) : Tensor();
    const Tensor grad_bias = bias_g ? empty_on({channels}, input.dtype(), index) : Tensor();
    const std::optional<Tensor> sum_opt = input_g ? std::optional<Tensor>(sum_dy) : std::nullopt;
    const std::optional<Tensor> sum_xmu_opt =
        input_g ? std::optional<Tensor>(sum_dy_xmu) : std::nullopt;
    const std::optional<Tensor> weight_grad_opt =
        weight_g ? std::optional<Tensor>(grad_weight) : std::nullopt;
    const std::optional<Tensor> bias_grad_opt =
        bias_g ? std::optional<Tensor>(grad_bias) : std::nullopt;
    AclArgs args;
    const AclTensorRef gr = args.tensor(grad_out);
    const AclTensorRef ir = args.tensor(input);
    const AclTensorRef mr = args.tensor(mean);
    const AclTensorRef vr = args.tensor(invstd);
    const AclMaybeTensorRef wr = args.maybe_tensor(weight);
    const AclMaybeTensorRef sr = args.maybe_tensor(sum_opt);
    const AclMaybeTensorRef sxr = args.maybe_tensor(sum_xmu_opt);
    const AclMaybeTensorRef gwr = args.maybe_tensor(weight_grad_opt);
    const AclMaybeTensorRef gbr = args.maybe_tensor(bias_grad_opt);
    batch_norm_reduce_backward_api().run(index, gr, ir, mr, vr, wr, input_g, weight_g, bias_g,
                                         sr, sxr, gwr, gbr);
    return {sum_dy, sum_dy_xmu, grad_weight, grad_bias};
}

// The elementwise stage of the distributed backward pass, turning the
// reductions into the input gradient.  ``count`` holds the element counts the
// reductions were taken over, summed into one divisor.
Tensor batch_norm_backward_elemt_kernel(
    const Tensor& grad_out, const Tensor& input, const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& weight, const Tensor& sum_dy, const Tensor& sum_dy_xmu,
    const Tensor& count) {
    bool native = native_float_on_device(input) && input.is_contiguous() &&
                  native_float_on_device(grad_out) && grad_out.dtype() == input.dtype() &&
                  grad_out.is_contiguous() && grad_out.sizes() == input.sizes() &&
                  input.dim() >= 2 && input.dim() <= kMaxAclDims && input.numel() > 0 &&
                  count.device() == input.device() && count.numel() > 0;
    int64_t channels = 0;
    const DType stats = batch_norm_stats_dtype(input.dtype());
    if (native) {
        channels = input.sizes()[1];
        const Device device = input.device();
        native = channel_vector(std::optional<Tensor>(mean), channels, stats, device) &&
                 channel_vector(std::optional<Tensor>(invstd), channels, stats, device) &&
                 channel_vector(std::optional<Tensor>(sum_dy), channels, stats, device) &&
                 channel_vector(std::optional<Tensor>(sum_dy_xmu), channels, stats, device) &&
                 (!weight.has_value() || !weight->defined() ||
                  channel_vector(weight, channels, input.dtype(), device)) &&
                 batch_norm_elemt_backward_api().valid();
    }
    if (!native) {
        return cpu_fallback::Kernel<"batch_norm_backward_elemt",
                                    sig::batch_norm_backward_elemt>::call(
            grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count);
    }
    const int index = index_of(input.device());
    // The divisor is read as floating point, whatever form the caller kept
    // the counts in.
    const Tensor count_f = cast_on_device(count, DType::Float32);
    const Tensor count_c = count_f.is_contiguous() ? count_f : contiguous_on_device(count_f);
    Tensor grad_input = empty_on(input.sizes().vec(), input.dtype(), index);
    AclArgs args;
    const AclTensorRef gr = args.tensor(grad_out);
    const AclTensorRef ir = args.tensor(input);
    const AclTensorRef mr = args.tensor(mean);
    const AclTensorRef vr = args.tensor(invstd);
    const AclMaybeTensorRef wr = args.maybe_tensor(weight);
    const AclTensorRef sr = args.tensor(sum_dy);
    const AclTensorRef sxr = args.tensor(sum_dy_xmu);
    const AclTensorRef cr = args.tensor(count_c);
    const AclTensorRef gxr = args.tensor(grad_input);
    batch_norm_elemt_backward_api().run(index, gr, ir, mr, vr, wr, sr, sxr, cr, gxr);
    return grad_input;
}

const OpApi& nll_loss_api() {
    static const OpApi api("aclnnNLLLoss");
    return api;
}

const OpApi& nll_loss_backward_api() {
    static const OpApi api("aclnnNLLLossBackward");
    return api;
}

// Number of classes along the channel dimension: C for (N, C, ..), or the
// only dimension for a 1-D input.
int64_t nll_classes(const Tensor& self) {
    return self.dim() == 1 ? self.sizes()[0] : self.sizes()[1];
}

bool native_nll_loss(const Tensor& self, const Tensor& target, const std::optional<Tensor>& weight,
                     const OpApi& api) {
    if (!self.device().is_privateuse1() || !target.device().is_privateuse1()) return false;
    if (!is_native_float(self.dtype()) || self.dim() == 0 || self.numel() == 0) return false;
    if (target.dtype() != DType::Int64) return false;
    // NLLLoss reads channel-first input: (N, C) or (N, C, d1..dk), with the
    // target (N) or (N, d1..dk); a 1-D input takes a scalar target.
    if (target.dim() != self.dim() - 1) return false;
    if (self.dim() == 1) {
        if (target.numel() != 1) return false;
    } else {
        if (target.sizes()[0] != self.sizes()[0]) return false;
        for (int64_t i = 2; i < self.dim(); ++i) {
            if (target.sizes()[static_cast<size_t>(i - 1)] != self.sizes()[static_cast<size_t>(i)])
                return false;
        }
    }
    if (has_negative_stride(self) || has_negative_stride(target)) return false;
    if (weight.has_value() && weight->defined()) {
        if (!weight->device().is_privateuse1() || !is_native_float(weight->dtype()) ||
            weight->dim() != 1 || weight->numel() != nll_classes(self)) {
            return false;
        }
    }
    return api.valid();
}

// Spatial dimensions move behind the channel one so the operator sees a
// matrix, then fold back after the reduction.
std::vector<int64_t> fold_perm(int64_t rank) {
    std::vector<int64_t> perm;
    perm.reserve(static_cast<size_t>(rank));
    perm.push_back(0);
    for (int64_t i = 2; i < rank; ++i) perm.push_back(i);
    perm.push_back(1);
    return perm;
}

// The channel-first operands folded to the two-dimensional form the operator
// reads: spatial dimensions join the batch, leaving (M, C) and (M,).
struct NllFolded {
    Tensor x;
    Tensor target;
    std::vector<int64_t> output_shape;
    int64_t batch = 0;
};

NllFolded fold_nll(const Tensor& self, const Tensor& target) {
    NllFolded folded;
    const Tensor x = self.is_contiguous() ? self : contiguous_on_device(self);
    const Tensor t = target.is_contiguous() ? target : contiguous_on_device(target);
    folded.output_shape = target.sizes().vec();
    if (self.dim() <= 2) {
        folded.x = self.dim() == 1 ? x.view({1, x.sizes()[0]}) : x;
        folded.target = t.view({t.numel()});
        folded.batch = folded.target.numel();
        return folded;
    }
    // (N, C, d1..dk) -> (N, d1..dk, C) -> (N * prod(d), C)
    const Tensor moved = x.permute(fold_perm(self.dim()));
    const Tensor flat = contiguous_on_device(moved);
    std::vector<int64_t> flat_shape;
    flat_shape.push_back(x.sizes()[0]);
    for (int64_t i = 2; i < self.dim(); ++i)
        flat_shape.push_back(x.sizes()[static_cast<size_t>(i)]);
    flat_shape.push_back(x.sizes()[1]);
    folded.x = flat.view(flat_shape).view({-1, x.sizes()[1]});
    folded.target = t.view({t.numel()});
    folded.batch = folded.target.numel();
    return folded;
}

// Gradient in the original rank from one shaped like the folded operands.
Tensor unfold_nll_grad(const Tensor& flat, const Tensor& self) {
    if (self.dim() <= 2) return flat.view(self.sizes().vec());
    std::vector<int64_t> moved_shape;
    moved_shape.push_back(self.sizes()[0]);
    for (int64_t i = 2; i < self.dim(); ++i)
        moved_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
    moved_shape.push_back(self.sizes()[1]);
    const std::vector<int64_t> perm = fold_perm(self.dim());
    std::vector<int64_t> inverse(perm.size(), 0);
    for (size_t i = 0; i < perm.size(); ++i)
        inverse[static_cast<size_t>(perm[i])] = static_cast<int64_t>(i);
    const Tensor moved = flat.view(moved_shape).permute(inverse);
    return contiguous_on_device(moved).view(self.sizes().vec());
}

std::tuple<Tensor, Tensor> nll_loss_forward_impl(const Tensor& self, const Tensor& target,
                                                 const std::optional<Tensor>& weight,
                                                 int64_t reduction, int64_t ignore_index) {
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const NllFolded folded = fold_nll(self, target);
    std::optional<Tensor> w = weight;
    if (w.has_value() && w->defined() && !w->is_contiguous()) w = contiguous_on_device(*w);
    if (!w.has_value() || !w->defined()) {
        // The operator requires a class-weight tensor; all-ones is the
        // unweighted loss the front end describes.
        w = ones_on(nll_classes(self), dtype, index);
    }

    const bool scalar_out = reduction != 0;
    Tensor out = empty_on(scalar_out ? std::vector<int64_t>{1}
                                     : std::vector<int64_t>{folded.batch},
                          dtype, index);
    Tensor total = empty_on({1}, dtype, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(folded.x);
    const AclTensorRef tr = args.tensor(folded.target);
    const AclMaybeTensorRef wr = args.maybe_tensor(w);
    const AclTensorRef or_ = args.tensor(out);
    const AclTensorRef twr = args.tensor(total);
    nll_loss_api().run(index, xr, tr, wr, reduction, ignore_index, or_, twr);
    // The loss and total weight are scalars; the operator's descriptors carry
    // one element, so the views hand back the same storage with the scalar
    // rank.
    const Tensor loss = scalar_out ? out.view({}) : out.view(folded.output_shape);
    return {loss, total.view({})};
}

// ``nll_loss`` is the front end the autograd graph calls; it reports the loss
// only.  The total weight the backward entry needs is produced by the
// dedicated forward kernel, so the loss of that pair is returned here.
Tensor nll_loss_kernel(const Tensor& self, const Tensor& target,
                       const std::optional<Tensor>& weight, int64_t reduction,
                       int64_t ignore_index) {
    if (!native_nll_loss(self, target, weight, nll_loss_api())) {
        return cpu_fallback::Kernel<"nll_loss", sig::nll_loss>::call(self, target, weight,
                                                                     reduction, ignore_index);
    }
    return std::get<0>(nll_loss_forward_impl(self, target, weight, reduction, ignore_index));
}

std::tuple<Tensor, Tensor> nll_loss_forward_kernel(const Tensor& self, const Tensor& target,
                                                   const std::optional<Tensor>& weight,
                                                   int64_t reduction, int64_t ignore_index) {
    if (!native_nll_loss(self, target, weight, nll_loss_api())) {
        return cpu_fallback::Kernel<"nll_loss_forward", sig::nll_loss_forward>::call(
            self, target, weight, reduction, ignore_index);
    }
    return nll_loss_forward_impl(self, target, weight, reduction, ignore_index);
}

Tensor nll_loss_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Tensor& target, const std::optional<Tensor>& weight,
                                int64_t reduction, int64_t ignore_index,
                                const Tensor& total_weight) {
    const bool native = native_nll_loss(self, target, weight, nll_loss_backward_api()) &&
                        total_weight.defined() && total_weight.device().is_privateuse1() &&
                        is_native_float(total_weight.dtype()) && !has_negative_stride(self) &&
                        !has_negative_stride(target);
    if (!native) {
        return cpu_fallback::Kernel<"nll_loss_backward", sig::nll_loss_backward>::call(
            grad_output, self, target, weight, reduction, ignore_index, total_weight);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const NllFolded folded = fold_nll(self, target);
    Tensor dx = empty_on(self.sizes().vec(), dtype, index);
    if (dx.numel() != 0) {
        const Tensor go = grad_output.is_contiguous() ? grad_output
                                                      : contiguous_on_device(grad_output);
        const Tensor grad =
            reduction == 0 ? go.view({folded.batch}) : go;
        const Tensor tw = total_weight.is_contiguous() ? total_weight
                                                       : contiguous_on_device(total_weight);
        std::optional<Tensor> w = weight;
        if (w.has_value() && w->defined() && !w->is_contiguous()) w = contiguous_on_device(*w);
        if (!w.has_value() || !w->defined()) {
            w = ones_on(nll_classes(self), dtype, index);
        }
        Tensor dx_flat = empty_on(folded.x.sizes().vec(), dtype, index);
        AclArgs args;
        const AclTensorRef gor = args.tensor(grad);
        const AclTensorRef xr = args.tensor(folded.x);
        const AclTensorRef tr = args.tensor(folded.target);
        const AclMaybeTensorRef wr = args.maybe_tensor(w);
        const AclTensorRef twr = args.tensor(tw);
        const AclTensorRef dxr = args.tensor(dx_flat);
        nll_loss_backward_api().run(index, gor, xr, tr, wr, reduction, ignore_index, twr, dxr);
        dx = unfold_nll_grad(dx_flat, self);
    }
    return dx;
}

// ``nll_loss2d`` is the same reduction for the four-dimensional shape; the
// front end routes 4-D input here instead of the generic operator.  Like the
// generic operator it reports the loss together with the total weight.
Tensor nll_loss2d_kernel(const Tensor& self, const Tensor& target,
                         const std::optional<Tensor>& weight,
                         int64_t reduction, int64_t ignore_index) {
    if (!native_nll_loss(self, target, weight, nll_loss_api())) {
        return cpu_fallback::Kernel<"nll_loss2d", sig::nll_loss2d>::call(
            self, target, weight, reduction, ignore_index);
    }
    return std::get<0>(nll_loss_forward_impl(self, target, weight, reduction, ignore_index));
}

std::tuple<Tensor, Tensor> nll_loss2d_forward_kernel(const Tensor& self, const Tensor& target,
                                                     const std::optional<Tensor>& weight,
                                                     int64_t reduction, int64_t ignore_index) {
    if (!native_nll_loss(self, target, weight, nll_loss_api())) {
        return cpu_fallback::Kernel<"nll_loss2d_forward", sig::nll_loss2d_forward>::call(
            self, target, weight, reduction, ignore_index);
    }
    return nll_loss_forward_impl(self, target, weight, reduction, ignore_index);
}

Tensor nll_loss2d_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Tensor& target, const std::optional<Tensor>& weight,
                                  int64_t reduction, int64_t ignore_index,
                                  const Tensor& total_weight) {
    const bool native = native_nll_loss(self, target, weight, nll_loss_backward_api()) &&
                        total_weight.defined() && total_weight.device().is_privateuse1() &&
                        is_native_float(total_weight.dtype()) && !has_negative_stride(self) &&
                        !has_negative_stride(target);
    if (!native) {
        return cpu_fallback::Kernel<"nll_loss2d_backward", sig::nll_loss2d_backward>::call(
            grad_output, self, target, weight, reduction, ignore_index, total_weight);
    }
    return nll_loss_backward_kernel(grad_output, self, target, weight, reduction, ignore_index,
                                    total_weight);
}


// -- cross_entropy_loss -----------------------------------------------------

const OpApi& cross_entropy_loss_api() {
    static const OpApi api("aclnnCrossEntropyLoss");
    return api;
}

Tensor cross_entropy_loss_kernel(const Tensor& self, const Tensor& target,
                                  const std::optional<Tensor>& weight, int64_t reduction,
                                  int64_t ignore_index, double label_smoothing) {
    const bool native = self.device().is_privateuse1() && target.device().is_privateuse1() &&
                        is_native_float(self.dtype()) && self.dim() <= kMaxAclDims &&
                        !has_negative_stride(self) && !has_negative_stride(target) &&
                        cross_entropy_loss_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"cross_entropy_loss", sig::cross_entropy_loss>::call(
            self, target, weight, reduction, ignore_index, label_smoothing);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    // Reduction: 0=none, 1=mean, 2=sum.
    const char* reduction_str = reduction == 0 ? "none" : reduction == 1 ? "mean" : "sum";
    const int64_t nd = self.dim();
    // The loss comes out as one entry per row, or as a single entry when the
    // rows are reduced; the per-row log probabilities are a companion the
    // operator always writes.
    std::vector<int64_t> out_shape;
    if (reduction == 0) {
        const int64_t class_dim = nd >= 2 ? 1 : 0;
        for (int64_t i = 0; i < nd; ++i) {
            if (i != class_dim) out_shape.push_back(self.sizes()[static_cast<size_t>(i)]);
        }
    } else {
        out_shape.push_back(1);
    }
    Tensor loss = empty_on(out_shape, dtype, index);
    if (loss.numel() == 0) return loss;
    // The per-row log probabilities and the two auxiliary losses are written
    // by the operator on every call, so their buffers are always provided.
    Tensor log_prob = empty_on(self.sizes().vec(), dtype, index);
    Tensor zloss = empty_on(out_shape, dtype, index);
    Tensor lse = empty_on({self.sizes()[0]}, dtype, index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef tr = args.tensor(target);
    const AclMaybeTensorRef wr = args.maybe_tensor(weight);
    const AclTensorRef lossr = args.tensor(loss);
    const AclTensorRef prober = args.tensor(log_prob);
    const AclTensorRef zlosr = args.tensor(zloss);
    const AclTensorRef lser = args.tensor(lse);
    cross_entropy_loss_api().run(index, xr, tr, wr, const_cast<char*>(reduction_str),
                                 ignore_index, label_smoothing, 0.0, false, lossr,
                                 prober, zlosr, lser);
    return reduction == 0 ? loss : loss.reshape({});
}

// -- renorm ------------------------------------------------------------------

// Every row along ``dim`` is rescaled so that its p-norm stays at or below the
// cap; the operator reads the exponent and the cap as scalars of the operand's
// own type.
Tensor renorm_kernel(const Tensor& self, const Scalar& p, int64_t dim, const Scalar& maxnorm) {
    static const OpApi api("aclnnRenorm");
    bool native = native_float_on_device(self) && self.dim() > 0 && api.valid();
    int64_t axis = dim;
    if (native) {
        axis = dim < 0 ? dim + self.dim() : dim;
        native = axis >= 0 && axis < self.dim();
    }
    if (!native) {
        return cpu_fallback::Kernel<"renorm", sig::renorm>::call(self, p, dim, maxnorm);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclScalarRef pr = args.scalar(p, self.dtype());
    const AclScalarRef capr = args.scalar(maxnorm, self.dtype());
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, pr, axis, capr, outr);
    return out;
}

Tensor& renorm__kernel(Tensor& self, const Scalar& p, int64_t dim, const Scalar& maxnorm) {
    static const OpApi api("aclnnInplaceRenorm");
    bool native = native_float_on_device(self) && self.dim() > 0 && api.valid();
    int64_t axis = dim;
    if (native) {
        axis = dim < 0 ? dim + self.dim() : dim;
        native = axis >= 0 && axis < self.dim();
    }
    if (!native) {
        return cpu_fallback::Kernel<"renorm_", sig::renorm_>::call(self, p, dim, maxnorm);
    }
    if (self.numel() == 0) return self;
    if (self.is_contiguous()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        api.run(index_of(self.device()), selfr, args.scalar(p, self.dtype()), axis,
                args.scalar(maxnorm, self.dtype()));
        return self;
    }
    strided_copy(self, renorm_kernel(self, p, dim, maxnorm));
    return self;
}

// -- embedding_renorm_ ---------------------------------------------------------

// Rows named by ``indices`` whose norm reaches past the bound are scaled back
// to it, in place on the weight matrix.
Tensor& embedding_renorm__kernel(Tensor& self, const Tensor& indices, double max_norm,
                                 double norm_type) {
    static const OpApi api("aclnnEmbeddingRenorm");
    const bool native = self.device().is_privateuse1() && indices.device().is_privateuse1() &&
                        self.dim() == 2 && self.numel() > 0 && is_native_float(self.dtype()) &&
                        indices.dtype() == DType::Int64 && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"embedding_renorm_", sig::embedding_renorm_>::call(
            self, indices, max_norm, norm_type);
    }
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef ir = args.tensor(indices);
    api.run(index_of(self.device()), selfr, ir, max_norm, norm_type);
    return self;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUNormalizationKernels) {
    m.impl("rms_norm", static_cast<sig::rms_norm*>(&rms_norm_kernel));
    m.impl("_fused_rms_norm", static_cast<sig::_fused_rms_norm*>(&fused_rms_norm_kernel));
    m.impl("_fused_rms_norm_backward",
           static_cast<sig::_fused_rms_norm_backward*>(&fused_rms_norm_backward_kernel));
    m.impl("layer_norm", static_cast<sig::layer_norm*>(&layer_norm_plain_kernel));
    m.impl("layer_norm_backward",
           static_cast<sig::layer_norm_backward*>(&layer_norm_public_backward_kernel));
    m.impl("instance_norm", static_cast<sig::instance_norm*>(&instance_norm_kernel));
    m.impl("instance_norm_backward",
           static_cast<sig::instance_norm_backward*>(&instance_norm_backward_kernel));
    m.impl("native_layer_norm", static_cast<sig::native_layer_norm*>(&layer_norm_kernel));
    m.impl("native_group_norm", static_cast<sig::native_group_norm*>(&native_group_norm_kernel));
    m.impl("native_group_norm_backward",
           static_cast<sig::native_group_norm_backward*>(&native_group_norm_backward_kernel));
    m.impl("batch_norm", static_cast<sig::batch_norm*>(&batch_norm_kernel));
    m.impl("batch_norm_backward",
           static_cast<sig::batch_norm_backward*>(&batch_norm_backward_kernel));
    m.impl("native_batch_norm", static_cast<sig::native_batch_norm*>(&batch_norm_native_kernel));
    m.impl("batch_norm_stats", static_cast<sig::batch_norm_stats*>(&batch_norm_stats_kernel));
    m.impl("batch_norm_elemt", static_cast<sig::batch_norm_elemt*>(&batch_norm_elemt_kernel));
    m.impl("batch_norm_gather_stats_with_counts",
           static_cast<sig::batch_norm_gather_stats_with_counts*>(&batch_norm_gather_stats_kernel));
    m.impl("native_batch_norm_backward",
           static_cast<sig::native_batch_norm_backward*>(&native_batch_norm_backward_kernel));
    m.impl("batch_norm_backward_reduce",
           static_cast<sig::batch_norm_backward_reduce*>(&batch_norm_backward_reduce_kernel));
    m.impl("batch_norm_backward_elemt",
           static_cast<sig::batch_norm_backward_elemt*>(&batch_norm_backward_elemt_kernel));
    m.impl("group_norm", static_cast<sig::group_norm*>(&group_norm_kernel));
    m.impl("group_norm_backward",
           static_cast<sig::group_norm_backward*>(&group_norm_backward_kernel));
    m.impl("native_layer_norm_backward",
           static_cast<sig::native_layer_norm_backward*>(&layer_norm_backward_kernel));
    m.impl("nll_loss", static_cast<sig::nll_loss*>(&nll_loss_kernel));
    m.impl("nll_loss_forward", static_cast<sig::nll_loss_forward*>(&nll_loss_forward_kernel));
    m.impl("nll_loss_backward", static_cast<sig::nll_loss_backward*>(&nll_loss_backward_kernel));
    m.impl("nll_loss2d", static_cast<sig::nll_loss2d*>(&nll_loss2d_kernel));
    m.impl("nll_loss2d_forward", static_cast<sig::nll_loss2d_forward*>(&nll_loss2d_forward_kernel));
    m.impl("nll_loss2d_backward",
           static_cast<sig::nll_loss2d_backward*>(&nll_loss2d_backward_kernel));
    m.impl("cross_entropy_loss", static_cast<sig::cross_entropy_loss*>(&cross_entropy_loss_kernel));
    m.impl("renorm", static_cast<sig::renorm*>(&renorm_kernel));
    m.impl("renorm_", static_cast<sig::renorm_*>(&renorm__kernel));
    m.impl("embedding_renorm_",
           static_cast<sig::embedding_renorm_*>(&embedding_renorm__kernel));
}

} // namespace npu
} // namespace tensorplay