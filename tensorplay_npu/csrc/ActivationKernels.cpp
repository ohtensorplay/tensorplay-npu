// Activation functions through the Ascend operator library, forward and the
// backward kernels autograd calls for them.  Every operator here reads a
// dense floating-point operand and writes a fresh result; operands that are
// integer, on the host, or unfavourably laid out take the host kernel.

#include <dlfcn.h>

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



bool native_operand(const Tensor& t) {
    return t.device().is_privateuse1() && is_native_float(t.dtype()) &&
           t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

// A dense, contiguous copy of ``self`` in its own type.
Tensor dense(const Tensor& self) { return compute_operand(self, self.dtype()); }

// The fused Ascend C kernels live in libtp_ascendc.so, built separately under
// ascendc/.  It is optional: when the build or the load is missing, the
// operator falls back to the operator library.  The handle is resolved once,
// in this order: the path in TENSORPLAY_NPU_ASCENDC_LIB, the plain library
// name, then the directories next to this extension module.
void* ascendc_kernel_library() {
    static void* handle = [] () -> void* {
        if (const char* path = std::getenv("TENSORPLAY_NPU_ASCENDC_LIB")) {
            if (*path != '\0') {
                if (void* h = dlopen(path, RTLD_LAZY | RTLD_LOCAL)) return h;
            }
        }
        if (void* h = dlopen("libtp_ascendc.so", RTLD_LAZY | RTLD_LOCAL)) return h;
        Dl_info info {};
        if (dladdr(reinterpret_cast<void*>(&ascendc_kernel_library), &info) != 0 &&
            info.dli_fname != nullptr) {
            std::string dir(info.dli_fname);
            const std::size_t slash = dir.find_last_of('/');
            if (slash != std::string::npos) {
                dir.resize(slash);
                for (const char* sub : {"/libtp_ascendc.so", "/lib/libtp_ascendc.so"}) {
                    if (void* h = dlopen((dir + sub).c_str(), RTLD_LAZY | RTLD_LOCAL)) return h;
                }
            }
        }
        return nullptr;
    }();
    return handle;
}

using PreluBackwardLaunch = int (*)(void*, const void*, const void*, const void*, void*, void*,
                                    unsigned, unsigned, unsigned);
using ChunkedCeOnlineLaunch = int (*)(void*, const void*, const void*, void*, void*, void*,
                                      unsigned, unsigned, unsigned);
using MhcResidualFusedLaunch = int (*)(void*, const void*, const void*, const void*, const void*,
                                       void*, unsigned, unsigned, unsigned);
using RopeKvCacheBf16Launch = int (*)(void*, const void*, const void*, const void*, const void*,
                                      const void*, const void*, const void*, const void*, void*,
                                      void*, void*, unsigned, unsigned, unsigned, unsigned,
                                      unsigned, unsigned, unsigned, unsigned);

extern "C" int tp_npu_ascendc_chunked_ce_online(void* stream, const void* logits_chunk,
                                                const void* targets, void* running_max,
                                                void* running_sumexp, void* target_logit,
                                                unsigned rows, unsigned chunk_v,
                                                unsigned vocab_offset) {
    void* handle = ascendc_kernel_library();
    if (handle == nullptr) return -1;
    static ChunkedCeOnlineLaunch launch =
        reinterpret_cast<ChunkedCeOnlineLaunch>(dlsym(handle, "tp_chunked_fused_ce_online_launch"));
    if (launch == nullptr) return -1;
    return launch(stream, logits_chunk, targets, running_max, running_sumexp, target_logit, rows,
                  chunk_v, vocab_offset);
}

extern "C" int tp_npu_ascendc_mhc_residual(void* stream, const void* streams,
                                           const void* branch_out, const void* h_res,
                                           const void* h_post, void* out, unsigned tokens,
                                           unsigned num_streams, unsigned hidden) {
    void* handle = ascendc_kernel_library();
    if (handle == nullptr) return -1;
    static MhcResidualFusedLaunch launch =
        reinterpret_cast<MhcResidualFusedLaunch>(dlsym(handle, "tp_mhc_residual_fused_launch"));
    if (launch == nullptr) return -1;
    return launch(stream, streams, branch_out, h_res, h_post, out, tokens, num_streams, hidden);
}

extern "C" int tp_npu_ascendc_mhc_residual_bf16(void* stream, const void* streams,
                                                const void* branch_out, const void* h_res,
                                                const void* h_post, void* out, unsigned tokens,
                                                unsigned num_streams, unsigned hidden) {
    void* handle = ascendc_kernel_library();
    if (handle == nullptr) return -1;
    static MhcResidualFusedLaunch launch =
        reinterpret_cast<MhcResidualFusedLaunch>(
            dlsym(handle, "tp_mhc_residual_bf16_fused_launch"));
    if (launch == nullptr) return -1;
    return launch(stream, streams, branch_out, h_res, h_post, out, tokens, num_streams, hidden);
}

extern "C" int tp_npu_ascendc_rope_kv_cache_bf16(
    void* stream, const void* q_in, const void* k_in, const void* v_in,
    const void* positions, const void* slot_mapping,
    const void* cos_cache, const void* sin_cache, const void* active,
    void* k_cache, void* v_cache, void* q_out,
    unsigned tokens, unsigned num_q_heads, unsigned num_kv_heads, unsigned head_dim,
    unsigned q_row_stride, unsigned k_row_stride, unsigned v_row_stride, unsigned has_active) {
    void* handle = ascendc_kernel_library();
    if (handle == nullptr) return -1;
    static RopeKvCacheBf16Launch launch =
        reinterpret_cast<RopeKvCacheBf16Launch>(dlsym(handle, "tp_rope_kv_cache_bf16_launch"));
    if (launch == nullptr) return -1;
    return launch(stream, q_in, k_in, v_in, positions, slot_mapping, cos_cache, sin_cache,
                  active, k_cache, v_cache, q_out, tokens, num_q_heads, num_kv_heads, head_dim,
                  q_row_stride, k_row_stride, v_row_stride, has_active);
}

// Both PReLU gradients in one launch.  The fused kernel walks the channels of
// a dense NCHW operand, so it applies when the slope broadcasts along that one
// axis and the operands are float32; anything else keeps the elementwise path.
bool fused_prelu_backward(const Tensor& self, const Tensor& grad_output, const Tensor& weight,
                          Tensor* grad_self, Tensor* grad_weight) {
    void* handle = ascendc_kernel_library();
    if (handle == nullptr) return false;
    static PreluBackwardLaunch launch =
        reinterpret_cast<PreluBackwardLaunch>(dlsym(handle, "tp_prelu_bwd_launch"));
    if (launch == nullptr) return false;
    if (self.dtype() != DType::Float32 || self.dim() < 2 || weight.dim() < 1 ||
        weight.dim() > self.dim() || grad_output.dim() != self.dim() ||
        grad_output.sizes() != self.sizes() || self.numel() >= (int64_t{1} << 31)) {
        return false;
    }
    const int64_t channels = self.sizes()[1];
    if (channels <= 0) return false;
    for (int64_t d = 0; d < weight.dim(); ++d) {
        const bool channel_axis = weight.dim() == 1 ? d == 0 : d == 1;
        if (channel_axis) {
            if (weight.sizes()[d] != channels) return false;
        } else if (weight.sizes()[d] != 1) {
            return false;
        }
    }
    // One run per (sample, channel) pair: the slope axis repeats once per sample,
    // so the flat pass over the operand must map every run back to its slope.
    const int64_t per_channel = self.numel() / (self.sizes()[0] * channels);
    if (per_channel <= 0) return false;
    const int64_t runs = self.sizes()[0] * channels;

    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const Tensor g = dense(grad_output);
    const Tensor w = weight.contiguous();
    Tensor dx = empty_on(x.sizes().vec(), x.dtype(), index);
    Tensor dw = empty_on(x.sizes().vec(), x.dtype(), index);
    if (dx.numel() == 0) return false;
    const int rc = launch(reinterpret_cast<void*>(npu::stream(index)),
                          bytes_of(x), bytes_of(g), bytes_of(w),
                          bytes_of(dx), bytes_of(dw),
                          static_cast<unsigned>(channels), static_cast<unsigned>(per_channel),
                          static_cast<unsigned>(runs));
    if (rc != 0) return false;
    *grad_self = std::move(dx);
    *grad_weight = std::move(dw);
    return true;
}


// One dense pass from ``self`` into a fresh result with no extra arguments.
Tensor unary_out(const Tensor& self, const OpApi& api) {
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return out;
}

// ``grad_output`` through an operator that also reads the forward operand,
// for the kernels whose derivative is a function of the input only.  The two
// operands must agree in shape and type, as autograd guarantees.
Tensor backward_pair(const Tensor& grad_output, const Tensor& self, const OpApi& api) {
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, dxr);
    return dx;
}

#define TP_NPU_ACT(NAME, API, SYM)                                               \
    Tensor NAME##_kernel(const Tensor& self) {                                   \
        static const OpApi api(API);                                             \
        if (!native_operand(self) || !api.valid()) {                             \
            return cpu_fallback::Kernel<#SYM, sig::SYM>::call(self);             \
        }                                                                        \
        return unary_out(self, api);                                             \
    }

TP_NPU_ACT(selu, "aclnnSelu", selu)
TP_NPU_ACT(log_sigmoid, "aclnnLogSigmoid", log_sigmoid)
TP_NPU_ACT(hardsigmoid, "aclnnHardsigmoid", hardsigmoid)
TP_NPU_ACT(mish, "aclnnMish", mish)
#undef TP_NPU_ACT

// -- elu --------------------------------------------------------------------

Tensor elu_kernel(const Tensor& self, const Scalar& alpha, const Scalar& scale,
                  const Scalar& input_scale) {
    static const OpApi api("aclnnElu");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"elu", sig::elu>::call(self, alpha, scale, input_scale);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(alpha, dtype), args.scalar(scale, dtype),
            args.scalar(input_scale, dtype), outr);
    return out;
}

Tensor elu_backward_kernel(const Tensor& grad_output, const Scalar& alpha, const Scalar& scale,
                           const Scalar& input_scale, bool is_result, const Tensor& self_or_result) {
    static const OpApi api("aclnnEluBackward");
    if (!native_operand(grad_output) || !native_operand(self_or_result) || !api.valid() ||
        grad_output.dtype() != self_or_result.dtype() ||
        grad_output.sizes().vec() != self_or_result.sizes().vec()) {
        return cpu_fallback::Kernel<"elu_backward", sig::elu_backward>::call(
            grad_output, alpha, scale, input_scale, is_result, self_or_result);
    }
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self_or_result, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, args.scalar(alpha, dtype), args.scalar(scale, dtype),
            args.scalar(input_scale, dtype), is_result, xr, dxr);
    return dx;
}

// -- leaky_relu -------------------------------------------------------------

Tensor leaky_relu_kernel(const Tensor& self, const Scalar& negative_slope) {
    static const OpApi api("aclnnLeakyRelu");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"leaky_relu", sig::leaky_relu>::call(self, negative_slope);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(negative_slope, dtype), outr);
    return out;
}

Tensor leaky_relu_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Scalar& negative_slope, bool self_is_result) {
    static const OpApi api("aclnnLeakyReluBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"leaky_relu_backward", sig::leaky_relu_backward>::call(
            grad_output, self, negative_slope, self_is_result);
    }
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, args.scalar(negative_slope, dtype), self_is_result, dxr);
    return dx;
}

// -- rrelu_with_noise --------------------------------------------------------

// The random stream is fixed, matching the other device random operators; the
// multiplier the operator writes into ``noise`` is what the backward pass
// multiplies by, so the buffer travels with the result.
constexpr int64_t kRreluSeed = 67280421310721ULL;
constexpr int64_t kRreluOffset = 0;

Tensor rrelu_with_noise_kernel(const Tensor& self, Tensor& noise, const Scalar& lower,
                               const Scalar& upper, bool training,
                               ::std::optional<Generator> generator) {
    static const OpApi api("aclnnRReluWithNoise");
    // The training draw writes one multiplier per input element into the
    // noise buffer, so that buffer has to be packed and large enough; the
    // evaluation form never touches it, it only has to be non-empty.
    const bool noise_ready =
        training ? (noise.is_contiguous() && noise.numel() >= self.numel())
                 : noise.numel() > 0;
    const bool native = native_operand(self) && noise.device().is_privateuse1() &&
                        noise.dtype() == self.dtype() && noise_ready &&
                        !generator.has_value() && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"rrelu_with_noise", sig::rrelu_with_noise>::call(
            self, noise, lower, upper, training, generator);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const Tensor x = dense(self);
    const Tensor n = compute_operand(noise, dtype);
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef nr = args.tensor(n);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, nr, args.scalar(lower, dtype), args.scalar(upper, dtype), training,
            kRreluSeed, kRreluOffset, outr);
    // Only the training draw records the multipliers; the evaluation mode is
    // a plain leaky form and leaves the buffer as the caller passed it.
    if (training && n.unsafeGetTensorImpl() != noise.unsafeGetTensorImpl()) {
        strided_copy(noise, n);
    }
    return out;
}

Tensor rrelu_with_noise_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                        const Tensor& noise, const Scalar& lower,
                                        const Scalar& upper, bool training,
                                        bool self_is_result) {
    if (!training) {
        return leaky_relu_backward_kernel(
            grad_output, self, Scalar((lower.toDouble() + upper.toDouble()) / 2.0),
            self_is_result);
    }
    if (!native_operand(grad_output) || !native_operand(noise) ||
        grad_output.dtype() != noise.dtype() ||
        noise.numel() != grad_output.numel()) {
        return cpu_fallback::Kernel<"rrelu_with_noise_backward",
                                    sig::rrelu_with_noise_backward>::call(
            grad_output, self, noise, lower, upper, training, self_is_result);
    }
    // The stored multiplier already carries the slope or one, so the gradient
    // is the incoming one scaled by it elementwise.
    const Tensor dy = compute_operand(grad_output, grad_output.dtype());
    const Tensor n = compute_operand(noise, dy.dtype());
    return dy.mul(n);
}

// The writing form computes the same result and replaces the caller's buffer;
// the noise operand comes back filled from the same launch.
Tensor& rrelu_with_noise__kernel(Tensor& self, Tensor& noise, const Scalar& lower,
                                 const Scalar& upper, bool training,
                                 ::std::optional<Generator> generator) {
    const Tensor out = rrelu_with_noise_kernel(self, noise, lower, upper, training, generator);
    strided_copy(self, out);
    return self;
}

// -- softplus ---------------------------------------------------------------

Tensor softplus_kernel(const Tensor& self, const Scalar& beta, const Scalar& threshold) {
    static const OpApi api("aclnnSoftplus");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"softplus", sig::softplus>::call(self, beta, threshold);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(beta, dtype), args.scalar(threshold, dtype), outr);
    return out;
}

Tensor softplus_backward_kernel(const Tensor& grad_output, const Tensor& self, const Scalar& beta,
                                const Scalar& threshold) {
    static const OpApi api("aclnnSoftplusBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"softplus_backward", sig::softplus_backward>::call(
            grad_output, self, beta, threshold);
    }
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, args.scalar(beta, dtype), args.scalar(threshold, dtype), dxr);
    return dx;
}

// -- mish -------------------------------------------------------------------

Tensor mish_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    static const OpApi api("aclnnMishBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"mish_backward", sig::mish_backward>::call(grad_output, self);
    }
    return backward_pair(grad_output, self, api);
}

// -- hardsigmoid ------------------------------------------------------------

Tensor hardsigmoid_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    static const OpApi api("aclnnHardsigmoidBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"hardsigmoid_backward", sig::hardsigmoid_backward>::call(
            grad_output, self);
    }
    return backward_pair(grad_output, self, api);
}

// -- hardswish --------------------------------------------------------------

// ``aclnn`` has no fused hard-swish forward on every release, so the same
// formula the host kernel evaluates is built from adds, clamp and mul:
// x * clamp(x + 3, 0, 6) / 6.
Tensor hardswish_kernel(const Tensor& self) {
    static const OpApi api("aclnnHardswish");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"hardswish", sig::hardswish>::call(self);
    }
    return unary_out(self, api);
}

Tensor hardswish_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    static const OpApi api("aclnnHardswishBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"hardswish_backward", sig::hardswish_backward>::call(
            grad_output, self);
    }
    return backward_pair(grad_output, self, api);
}

// -- prelu ------------------------------------------------------------------

Tensor prelu_kernel(const Tensor& self, const Tensor& weight) {
    static const OpApi api("aclnnPrelu");
    const bool channel_weight =
        weight.dim() == 1 && (self.dim() < 2 ? weight.numel() == 1
                                            : self.sizes()[1] == weight.sizes()[0]);
    if (!native_operand(self) || !native_operand(weight) || !api.valid() || !channel_weight ||
        weight.dtype() != self.dtype()) {
        return cpu_fallback::Kernel<"prelu", sig::prelu>::call(self, weight);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const Tensor w = compute_operand(weight, x.dtype());
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef wr = args.tensor(w);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, wr, outr);
    return out;
}

// The uncoupled slope form broadcasts its weight over the trailing axes of the
// input rather than over a named channel axis, so a weight shaped (1, C, 1, 1)
// — the usual shape on the way in — is the per-channel form once squeezed, and
// any other broadcast shape runs as the two elementwise steps it stands for.
Tensor prelu_broadcast_kernel(const Tensor& self, const Tensor& weight) {
    static const OpApi api("aclnnPrelu");
    const bool native = native_operand(self) && native_operand(weight) &&
                        weight.dtype() == self.dtype();
    auto host = [&] {
        return cpu_fallback::Kernel<"_prelu_kernel", sig::_prelu_kernel>::call(self, weight);
    };
    if (!native) return host();
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    // The per-channel entry point takes a one-dimensional slope, which covers
    // a matrix whose last axis is the channel axis and a slope already laid out
    // along that axis.
    const bool channel_form =
        (self.dim() >= 2 && weight.dim() == 1 && weight.numel() == self.sizes()[1]) ||
        (self.dim() == 4 && weight.dim() == 4 && weight.sizes()[0] == 1 &&
         weight.sizes()[2] == 1 && weight.sizes()[3] == 1 &&
         weight.sizes()[1] == self.sizes()[1]);
    if (channel_form && api.valid()) {
        const Tensor slope = weight.dim() == 1
                                 ? weight
                                 : weight.reshape({weight.sizes()[1]}).contiguous();
        Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
        if (out.numel() == 0) return out;
        AclArgs args;
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef wr = args.tensor(slope);
        const AclTensorRef outr = args.tensor(out);
        api.run(index, xr, wr, outr);
        return out;
    }
    const Tensor scaled = x.mul(weight);
    if (!scaled.device().is_privateuse1()) return host();
    const Tensor out = Tensor::where(x.gt(Scalar(0.0)), x, scaled);
    if (!out.device().is_privateuse1()) return host();
    return out;
}

// The adjoint of the elementwise slope form: positive lanes pass the
// incoming gradient through, the others take the slope, and the slope's own
// gradient is the input it scaled.  Both answers carry the broadcast shape of
// the three operands; folding the slope gradient onto the weight shape is the
// caller's job.
std::tuple<Tensor, Tensor> prelu_kernel_backward(const Tensor& grad_output, const Tensor& self,
                                                 const Tensor& weight) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_prelu_kernel_backward",
                                    sig::_prelu_kernel_backward>::call(grad_output, self, weight);
    };
    if (!native_operand(self) || !native_operand(grad_output) || !native_operand(weight) ||
        self.dtype() != weight.dtype() || self.dtype() != grad_output.dtype()) {
        return host();
    }
    // Both answers carry the broadcast shape of the three operands: the slope's
    // gradient is not reduced here, because the caller folds it onto the slope
    // shape after summing the axes that broadcast it.
    //
    // ``aclnnPreluBackward`` is not usable here even for the dense slope a caller
    // may pass: the operator demands a slope of one element or of the channel
    // count, and answers the slope gradient over that reduced shape, while this
    // entry point owes the broadcast one.
    Tensor fused_self;
    Tensor fused_weight;
    if (fused_prelu_backward(self, grad_output, weight, &fused_self, &fused_weight)) {
        return {fused_self, fused_weight};
    }
    const Tensor positive = self.gt(Scalar(0.0));
    const Tensor grad_self = Tensor::where(positive, grad_output, weight.mul(grad_output));
    const Tensor grad_weight = Tensor::where(positive, Scalar(0.0), self.mul(grad_output));
    if (!grad_self.device().is_privateuse1() || !grad_weight.device().is_privateuse1()) {
        return host();
    }
    return {grad_self, grad_weight};
}

// -- log_sigmoid backward ---------------------------------------------------

Tensor log_sigmoid_backward_kernel(const Tensor& grad_output, const Tensor& self) {
    static const OpApi api("aclnnLogSigmoidBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"log_sigmoid_backward", sig::log_sigmoid_backward>::call(
            grad_output, self);
    }
    // The third operand is the forward buffer; this operator does not read
    // it, and the forward kernel here does not keep one.
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, xr, dxr);
    return dx;
}

// -- shrink family ----------------------------------------------------------

Tensor softshrink_kernel(const Tensor& self, const Scalar& lambd) {
    static const OpApi api("aclnnSoftshrink");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"softshrink", sig::softshrink>::call(self, lambd);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(lambd, dtype), outr);
    return out;
}

Tensor softshrink_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Scalar& lambd) {
    static const OpApi api("aclnnSoftshrinkBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"softshrink_backward", sig::softshrink_backward>::call(
            grad_output, self, lambd);
    }
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, args.scalar(lambd, dtype), dxr);
    return dx;
}

Tensor hardshrink_kernel(const Tensor& self, const Scalar& lambd) {
    static const OpApi api("aclnnHardshrink");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"hardshrink", sig::hardshrink>::call(self, lambd);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(lambd, dtype), outr);
    return out;
}

Tensor hardshrink_backward_kernel(const Tensor& grad_out, const Tensor& self, const Scalar& lambd) {
    static const OpApi api("aclnnHardshrinkBackward");
    if (!native_operand(grad_out) || !native_operand(self) || !api.valid() ||
        grad_out.dtype() != self.dtype() ||
        grad_out.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"hardshrink_backward", sig::hardshrink_backward>::call(
            grad_out, self, lambd);
    }
    const int index = index_of(grad_out.device());
    const DType dtype = grad_out.dtype();
    const Tensor dy = compute_operand(grad_out, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, args.scalar(lambd, dtype), dxr);
    return dx;
}

// -- threshold / hardtanh ---------------------------------------------------

Tensor threshold_kernel(const Tensor& self, const Scalar& threshold, const Scalar& value) {
    static const OpApi api("aclnnThreshold");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"threshold", sig::threshold>::call(self, threshold, value);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(threshold, dtype), args.scalar(value, dtype), outr);
    return out;
}

Tensor hardtanh_kernel(const Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    static const OpApi api("aclnnHardtanh");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"hardtanh", sig::hardtanh>::call(self, min_val, max_val);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(min_val, dtype), args.scalar(max_val, dtype), outr);
    return out;
}

Tensor hardtanh_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const Scalar& min_val, const Scalar& max_val) {
    static const OpApi api("aclnnHardtanhBackward");
    if (!native_operand(grad_output) || !native_operand(self) || !api.valid() ||
        grad_output.dtype() != self.dtype() ||
        grad_output.sizes().vec() != self.sizes().vec()) {
        return cpu_fallback::Kernel<"hardtanh_backward", sig::hardtanh_backward>::call(
            grad_output, self, min_val, max_val);
    }
    const int index = index_of(grad_output.device());
    const DType dtype = grad_output.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(dy.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, args.scalar(min_val, dtype), args.scalar(max_val, dtype), dxr);
    return dx;
}

// -- relu6 ------------------------------------------------------------------

Tensor relu6_kernel(const Tensor& self) {
    static const OpApi api("aclnnClamp");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"relu6", sig::relu6>::call(self);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(Scalar(0), dtype), args.scalar(Scalar(6), dtype), outr);
    return out;
}

// -- celu -------------------------------------------------------------------

Tensor celu_kernel(const Tensor& self, const Scalar& alpha) {
    static const OpApi api("aclnnCelu");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"celu", sig::celu>::call(self, alpha);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, args.scalar(alpha, dtype), outr);
    return out;
}

// -- tanhshrink -------------------------------------------------------------

// x - tanh(x)
Tensor tanhshrink_kernel(const Tensor& self) {
    static const OpApi tanh_api("aclnnTanh");
    static const OpApi sub_api("aclnnSub");
    if (!native_operand(self) || !tanh_api.valid() || !sub_api.valid()) {
        return cpu_fallback::Kernel<"tanhshrink", sig::tanhshrink>::call(self);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    const DType dtype = x.dtype();
    Tensor squashed = empty_on(x.sizes().vec(), dtype, index);
    Tensor out = empty_on(x.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    {
        AclArgs args;
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef sr = args.tensor(squashed);
        tanh_api.run(index, xr, sr);
    }
    {
        AclArgs args;
        const AclTensorRef xr = args.tensor(x);
        const AclTensorRef sr = args.tensor(squashed);
        const AclTensorRef outr = args.tensor(out);
        sub_api.run(index, xr, sr, args.scalar(Scalar(1), dtype), outr);
    }
    return out;
}

// -- glu --------------------------------------------------------------------

// Split ``self`` in half along ``dim``; the result is a * sigmoid(b).
Tensor glu_kernel(const Tensor& self, int64_t dim) {
    static const OpApi api("aclnnGlu");
    if (!native_operand(self) || self.dim() == 0 || !api.valid()) {
        return cpu_fallback::Kernel<"glu", sig::glu>::call(self, dim);
    }
    const int64_t nd = self.dim();
    const int64_t axis = dim < 0 ? dim + nd : dim;
    const int64_t width =
        axis < 0 || axis >= nd ? -1 : self.sizes()[static_cast<size_t>(axis)];
    if (width < 0 || width % 2 != 0) {
        return cpu_fallback::Kernel<"glu", sig::glu>::call(self, dim);
    }
    const int index = index_of(self.device());
    const Tensor x = dense(self);
    std::vector<int64_t> out_shape = x.sizes().vec();
    out_shape[static_cast<size_t>(axis)] /= 2;
    Tensor out = empty_on(out_shape, x.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, axis, outr);
    return out;
}

// The gradient of the gate split; the operator reads the split operand and the
// incoming gradient and writes the full-width gradient in one pass.
Tensor glu_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim) {
    static const OpApi api("aclnnGluBackward");
    if (!native_operand(self) || !native_operand(grad_output) ||
        grad_output.dtype() != self.dtype() || self.dim() == 0 || !api.valid()) {
        return cpu_fallback::Kernel<"glu_backward", sig::glu_backward>::call(
            grad_output, self, dim);
    }
    const int64_t nd = self.dim();
    int64_t axis = dim < 0 ? dim + nd : dim;
    if (axis < 0 || axis >= nd) {
        return cpu_fallback::Kernel<"glu_backward", sig::glu_backward>::call(
            grad_output, self, dim);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    const Tensor dy = compute_operand(grad_output, dtype);
    const Tensor x = compute_operand(self, dtype);
    Tensor dx = empty_on(x.sizes().vec(), dtype, index);
    if (dx.numel() == 0) return dx;
    AclArgs args;
    const AclTensorRef dyr = args.tensor(dy);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef dxr = args.tensor(dx);
    api.run(index, dyr, xr, axis, dxr);
    return dx;
}

// -- in-place activations ----------------------------------------------------

// The writing variants follow the same two shapes as the elementwise ones: a
// dedicated writing operator where the library has one, otherwise a fresh
// result copied back over the operand.
#define TP_NPU_ACT_INPLACE(NAME, API_IN, API_PLAIN, SYM)                          \
    Tensor& NAME##__kernel(Tensor& self) {                                        \
        static const OpApi inplace(API_IN);                                       \
        static const OpApi plain(API_PLAIN);                                      \
        if (!native_operand(self)) {                                              \
            return cpu_fallback::Kernel<#SYM "_", sig::SYM##_>::call(self);       \
        }                                                                         \
        if (self.is_contiguous() && inplace.valid()) {                            \
            AclArgs args;                                                         \
            const AclTensorRef selfr = args.tensor(self);                         \
            inplace.run(index_of(self.device()), selfr);                          \
            return self;                                                          \
        }                                                                         \
        if (!plain.valid()) {                                                     \
            return cpu_fallback::Kernel<#SYM "_", sig::SYM##_>::call(self);       \
        }                                                                         \
        /* The reading form writes its result where it reads, so a dense */      \
        /* operand is updated by one pass over its own storage. */               \
        if (self.is_contiguous()) {                                               \
            AclArgs args;                                                         \
            const AclTensorRef input = args.tensor(self);                         \
            const AclTensorRef result = args.tensor(self);                        \
            plain.run(index_of(self.device()), input, result);                    \
            return self;                                                          \
        }                                                                         \
        const Tensor result = unary_out(self, plain);                             \
        strided_copy(self, result);                                               \
        return self;                                                              \
    }

TP_NPU_ACT_INPLACE(hardsigmoid, "aclnnInplaceHardsigmoid", "aclnnHardsigmoid", hardsigmoid)
TP_NPU_ACT_INPLACE(hardswish, "aclnnInplaceHardswish", "aclnnHardswish", hardswish)
TP_NPU_ACT_INPLACE(mish, "", "aclnnMish", mish)
TP_NPU_ACT_INPLACE(selu, "", "aclnnSelu", selu)
#undef TP_NPU_ACT_INPLACE

Tensor& elu__kernel(Tensor& self, const Scalar& alpha, const Scalar& scale,
                    const Scalar& input_scale) {
    static const OpApi inplace("aclnnInplaceElu");
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"elu_", sig::elu_>::call(self, alpha, scale, input_scale);
    }
    if (self.is_contiguous() && inplace.valid()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const DType dtype = self.dtype();
        inplace.run(index_of(self.device()), selfr, args.scalar(alpha, dtype),
                    args.scalar(scale, dtype), args.scalar(input_scale, dtype));
        return self;
    }
    strided_copy(self, elu_kernel(self, alpha, scale, input_scale));
    return self;
}

Tensor& celu__kernel(Tensor& self, const Scalar& alpha) {
    static const OpApi inplace("aclnnInplaceCelu");
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"celu_", sig::celu_>::call(self, alpha);
    }
    if (self.is_contiguous() && inplace.valid()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        inplace.run(index_of(self.device()), selfr, args.scalar(alpha, self.dtype()));
        return self;
    }
    strided_copy(self, celu_kernel(self, alpha));
    return self;
}

Tensor& leaky_relu__kernel(Tensor& self, const Scalar& negative_slope) {
    static const OpApi inplace("aclnnInplaceLeakyRelu");
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"leaky_relu_", sig::leaky_relu_>::call(self, negative_slope);
    }
    if (self.is_contiguous() && inplace.valid()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        inplace.run(index_of(self.device()), selfr,
                    args.scalar(negative_slope, self.dtype()));
        return self;
    }
    strided_copy(self, leaky_relu_kernel(self, negative_slope));
    return self;
}

Tensor& hardtanh__kernel(Tensor& self, const Scalar& min_val, const Scalar& max_val) {
    static const OpApi inplace("aclnnInplaceHardtanh");
    if (!native_operand(self)) {
        return cpu_fallback::Kernel<"hardtanh_", sig::hardtanh_>::call(self, min_val, max_val);
    }
    if (self.is_contiguous() && inplace.valid()) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const DType dtype = self.dtype();
        inplace.run(index_of(self.device()), selfr, args.scalar(min_val, dtype),
                    args.scalar(max_val, dtype));
        return self;
    }
    strided_copy(self, hardtanh_kernel(self, min_val, max_val));
    return self;
}

Tensor& threshold__kernel(Tensor& self, const Scalar& threshold, const Scalar& value) {
    static const OpApi api("aclnnInplaceThreshold");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"threshold_", sig::threshold_>::call(self, threshold, value);
    }
    if (self.numel() == 0) return self;
    const DType dtype = self.dtype();
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    api.run(index_of(self.device()), selfr, args.scalar(threshold, dtype),
            args.scalar(value, dtype));
    return self;
}

// The clamp has no writing entry of its own, so the reading form takes the
// operand's own storage as its destination.
Tensor& relu6__kernel(Tensor& self) {
    static const OpApi api("aclnnClamp");
    if (!native_operand(self) || !api.valid()) {
        return cpu_fallback::Kernel<"relu6_", sig::relu6_>::call(self);
    }
    if (self.numel() == 0) return self;
    const DType dtype = self.dtype();
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef result = args.tensor(self);
    api.run(index_of(self.device()), selfr, args.scalar(Scalar(0), dtype),
            args.scalar(Scalar(6), dtype), result);
    return self;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUActivationKernels) {
    m.impl("elu", static_cast<sig::elu*>(&elu_kernel));
    m.impl("elu_backward", static_cast<sig::elu_backward*>(&elu_backward_kernel));
    m.impl("leaky_relu", static_cast<sig::leaky_relu*>(&leaky_relu_kernel));
    m.impl("rrelu_with_noise", static_cast<sig::rrelu_with_noise*>(&rrelu_with_noise_kernel));
    m.impl("rrelu_with_noise_", static_cast<sig::rrelu_with_noise_*>(&rrelu_with_noise__kernel));
    m.impl("rrelu_with_noise_backward",
           static_cast<sig::rrelu_with_noise_backward*>(&rrelu_with_noise_backward_kernel));
    m.impl("leaky_relu_backward",
           static_cast<sig::leaky_relu_backward*>(&leaky_relu_backward_kernel));
    m.impl("softplus", static_cast<sig::softplus*>(&softplus_kernel));
    m.impl("softplus_backward", static_cast<sig::softplus_backward*>(&softplus_backward_kernel));
    m.impl("mish", static_cast<sig::mish*>(&mish_kernel));
    m.impl("mish_backward", static_cast<sig::mish_backward*>(&mish_backward_kernel));
    m.impl("hardswish", static_cast<sig::hardswish*>(&hardswish_kernel));
    m.impl("hardswish_backward", static_cast<sig::hardswish_backward*>(&hardswish_backward_kernel));
    m.impl("hardsigmoid", static_cast<sig::hardsigmoid*>(&hardsigmoid_kernel));
    m.impl("hardsigmoid_backward",
           static_cast<sig::hardsigmoid_backward*>(&hardsigmoid_backward_kernel));
    m.impl("prelu", static_cast<sig::prelu*>(&prelu_kernel));
    m.impl("log_sigmoid", static_cast<sig::log_sigmoid*>(&log_sigmoid_kernel));
    m.impl("log_sigmoid_backward",
           static_cast<sig::log_sigmoid_backward*>(&log_sigmoid_backward_kernel));
    m.impl("softshrink", static_cast<sig::softshrink*>(&softshrink_kernel));
    m.impl("softshrink_backward",
           static_cast<sig::softshrink_backward*>(&softshrink_backward_kernel));
    m.impl("hardshrink", static_cast<sig::hardshrink*>(&hardshrink_kernel));
    m.impl("hardshrink_backward",
           static_cast<sig::hardshrink_backward*>(&hardshrink_backward_kernel));
    m.impl("threshold", static_cast<sig::threshold*>(&threshold_kernel));
    m.impl("hardtanh", static_cast<sig::hardtanh*>(&hardtanh_kernel));
    m.impl("hardtanh_backward", static_cast<sig::hardtanh_backward*>(&hardtanh_backward_kernel));
    m.impl("relu6", static_cast<sig::relu6*>(&relu6_kernel));
    m.impl("celu", static_cast<sig::celu*>(&celu_kernel));
    m.impl("tanhshrink", static_cast<sig::tanhshrink*>(&tanhshrink_kernel));
    m.impl("glu", static_cast<sig::glu*>(&glu_kernel));
    m.impl("glu_backward", static_cast<sig::glu_backward*>(&glu_backward_kernel));
    m.impl("_prelu_kernel", static_cast<sig::_prelu_kernel*>(&prelu_broadcast_kernel));
    m.impl("_prelu_kernel_backward",
           static_cast<sig::_prelu_kernel_backward*>(&prelu_kernel_backward));
    // In-place forms.
    m.impl("elu_", static_cast<sig::elu_*>(&elu__kernel));
    m.impl("celu_", static_cast<sig::celu_*>(&celu__kernel));
    m.impl("leaky_relu_", static_cast<sig::leaky_relu_*>(&leaky_relu__kernel));
    m.impl("hardtanh_", static_cast<sig::hardtanh_*>(&hardtanh__kernel));
    m.impl("threshold_", static_cast<sig::threshold_*>(&threshold__kernel));
    m.impl("relu6_", static_cast<sig::relu6_*>(&relu6__kernel));
    m.impl("hardsigmoid_", static_cast<sig::hardsigmoid_*>(&hardsigmoid__kernel));
    m.impl("hardswish_", static_cast<sig::hardswish_*>(&hardswish__kernel));
    m.impl("mish_", static_cast<sig::mish_*>(&mish__kernel));
    m.impl("selu", static_cast<sig::selu*>(&selu_kernel));
    m.impl("selu_", static_cast<sig::selu_*>(&selu__kernel));
}

} // namespace npu
} // namespace tensorplay
