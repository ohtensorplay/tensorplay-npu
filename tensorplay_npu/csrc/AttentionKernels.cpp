// Rotary position embedding, the fused query/key rotation and the
// per-head bias-add-and-rescale preprocessing for multi-head attention.
//
// The rotary ops are elementwise rotations of adjacent lane pairs; the
// preprocessing op is a view/metadata rearrangement with a scalar rescale,
// and both stay on the device when the operands are dense device tensors.

#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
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

bool on_device(const Tensor& t) { return t.device().is_privateuse1(); }

// The rotary rotation of adjacent lane pairs of the last dimension:
//   out[..., 2t]   = x[..., 2t] * cos[..., t] - x[..., 2t+1] * sin[..., t]
//   out[..., 2t+1] = x[..., 2t] * sin[..., t] + x[..., 2t+1] * cos[..., t]
// The lane pair stays packed in the last dimension of the answer.
Tensor rotary_single(const Tensor& input, const Tensor& cos, const Tensor& sin,
                     int64_t position_offset, bool negate_sin) {
    const int64_t half = input.size(-1) / 2;
    std::vector<int64_t> sizes = input.sizes().vec();
    sizes.back() = half;
    sizes.push_back(2);
    Tensor x = input.reshape(sizes);
    Tensor x0 = x.select(-1, 0);
    Tensor x1 = x.select(-1, 1);
    Tensor c = cos;
    Tensor s = sin;
    if (cos.dim() == 2) {
        const int64_t tokens = input.size(-2);
        c = cos.narrow(0, position_offset, tokens);
        s = sin.narrow(0, position_offset, tokens);
    }
    if (negate_sin) s = s.neg();
    Tensor o0 = x0.mul(c).sub(x1.mul(s));
    Tensor o1 = x0.mul(s).add(x1.mul(c));
    if (!o0.device().is_privateuse1() || !o1.device().is_privateuse1()) {
        return o0;
    }
    Tensor out = Tensor::stack({o0, o1}, -1);
    return out.reshape(input.sizes().vec());
}

// The common guard of the rotary ops; the cosine and sine tables must be
// dense device tensors of the operand's own width, either one row or a
// two-dimensional table of positions.
bool rotary_native(const Tensor& input, const Tensor& cos, const Tensor& sin) {
    return on_device(input) && on_device(cos) && on_device(sin) &&
           is_native_float(input.dtype()) && input.dtype() == cos.dtype() &&
           input.dtype() == sin.dtype() && cos.dtype() == sin.dtype() &&
           input.dim() >= 2 && (input.size(-1) & 1) == 0 &&
           cos.dim() == sin.dim() && cos.dim() >= 1 && cos.dim() <= 2 &&
           cos.size(-1) == input.size(-1) / 2 &&
           sin.size(-1) == input.size(-1) / 2 &&
           input.dim() <= kMaxAclDims && !has_negative_stride(input);
}

Tensor rotary_embedding_kernel(const Tensor& input, const Tensor& cos,
                               const Tensor& sin, int64_t position_offset) {
    auto host = [&] {
        return cpu_fallback::Kernel<"rotary_embedding",
                                    sig::rotary_embedding>::call(
            input, cos, sin, position_offset);
    };
    if (!rotary_native(input, cos, sin)) return host();
    if (cos.dim() == 1 && position_offset != 0) return host();
    if (cos.dim() == 2 &&
        cos.size(0) < position_offset + input.size(-2)) return host();
    Tensor out = rotary_single(input, cos, sin, position_offset, false);
    return out.device().is_privateuse1() ? out : host();
}

// The adjoint of the rotation: the same rotation with the sine negated, so
// the transpose of the orthogonal map is applied to the incoming gradient.
Tensor rotary_embedding_backward_kernel(const Tensor& grad_out,
                                        const Tensor& cos, const Tensor& sin,
                                        int64_t position_offset) {
    auto host = [&] {
        return cpu_fallback::Kernel<"rotary_embedding_backward",
                                    sig::rotary_embedding_backward>::call(
            grad_out, cos, sin, position_offset);
    };
    if (!rotary_native(grad_out, cos, sin)) return host();
    if (cos.dim() == 1 && position_offset != 0) return host();
    if (cos.dim() == 2 &&
        cos.size(0) < position_offset + grad_out.size(-2)) return host();
    Tensor out = rotary_single(grad_out, cos, sin, position_offset, true);
    return out.device().is_privateuse1() ? out : host();
}

// The fused rotation of a query and a key of matching rank, token length and
// head width, each rotated against its own token table.
std::tuple<Tensor, Tensor> fused_rope_kernel(const Tensor& query,
                                             const Tensor& key,
                                             const Tensor& cos,
                                             const Tensor& sin,
                                             int64_t position_offset) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fused_rope", sig::fused_rope>::call(
            query, key, cos, sin, position_offset);
    };
    if (!rotary_native(query, cos, sin) || !rotary_native(key, cos, sin) ||
        query.dim() != key.dim() || query.size(-1) != key.size(-1) ||
        query.size(-2) != key.size(-2) || query.dtype() != key.dtype()) {
        return host();
    }
    if (cos.dim() == 1 && position_offset != 0) return host();
    if (cos.dim() == 2 &&
        cos.size(0) < position_offset + query.size(-2)) return host();
    Tensor q = rotary_single(query, cos, sin, position_offset, false);
    Tensor k = rotary_single(key, cos, sin, position_offset, false);
    if (!q.device().is_privateuse1() || !k.device().is_privateuse1()) {
        return host();
    }
    return std::make_tuple(q, k);
}

// Fused multi-head-attention preprocessing: split the packed query/key/value
// into three per-head tensors, add the matching bias and rescale the query
// branch by the inverse square root of the per-head width.
std::tuple<Tensor, Tensor, Tensor> transform_bias_rescale_qkv_kernel(
        const Tensor& qkv, const Tensor& qkv_bias, int64_t num_heads) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_transform_bias_rescale_qkv",
                                    sig::_transform_bias_rescale_qkv>::call(
            qkv, qkv_bias, num_heads);
    };
    if (!on_device(qkv) || !on_device(qkv_bias) ||
        !is_native_float(qkv.dtype()) || qkv.dtype() != qkv_bias.dtype() ||
        qkv.dim() != 3) {
        return host();
    }
    const int64_t B = qkv.size(0);
    const int64_t T = qkv.size(1);
    const int64_t triple = qkv.size(2);
    if (triple % 3 != 0 || num_heads <= 0) return host();
    const int64_t D = triple / 3;
    if (D % num_heads != 0) return host();
    if (qkv_bias.dim() != 1 || qkv_bias.numel() != triple) return host();
    const int64_t dim_per_head = D / num_heads;
    if (dim_per_head <= 0) return host();
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim_per_head));

    Tensor packed = qkv.reshape({B, T, 3, num_heads, dim_per_head});
    Tensor q = packed.select(2, 0);
    Tensor k = packed.select(2, 1);
    Tensor v = packed.select(2, 2);
    Tensor qb = qkv_bias.narrow(0, 0, D)
                    .reshape({1, 1, num_heads, dim_per_head});
    Tensor kb = qkv_bias.narrow(0, D, D)
                    .reshape({1, 1, num_heads, dim_per_head});
    Tensor vb = qkv_bias.narrow(0, 2 * D, D)
                    .reshape({1, 1, num_heads, dim_per_head});
    Tensor q_out = q.add(qb).mul(Scalar(scale)).permute({0, 2, 1, 3});
    Tensor k_out = k.add(kb).permute({0, 2, 1, 3});
    Tensor v_out = v.add(vb).permute({0, 2, 1, 3});
    if (!q_out.device().is_privateuse1() || !k_out.device().is_privateuse1() ||
        !v_out.device().is_privateuse1()) {
        return host();
    }
    return std::make_tuple(q_out, k_out, v_out);
}

// -- scaled dot-product attention --------------------------------------------

// The dense math form of attention: scores = Q K^T * scale, a row softmax,
// then the weighted value.  The device path covers the unmasked, undropped,
// non-causal, ungrouped case; anything else takes the host.
bool sdpa_forward_native(const Tensor& query, const Tensor& key,
                         const Tensor& value,
                         const std::optional<Tensor>& attn_mask, double dropout_p,
                         bool is_causal,
                         const std::optional<Tensor>& dropout_mask,
                         bool enable_gqa) {
    return on_device(query) && on_device(key) && on_device(value) &&
           is_native_float(query.dtype()) && query.dtype() == key.dtype() &&
           query.dtype() == value.dtype() && !attn_mask.has_value() &&
           dropout_p == 0.0 && !is_causal && !dropout_mask.has_value() &&
           !enable_gqa && query.dim() >= 2 && key.dim() == query.dim() &&
           value.dim() == query.dim() && key.size(-1) == query.size(-1) &&
           key.size(-2) == value.size(-2) && query.dim() <= kMaxAclDims &&
           !has_negative_stride(query) && !has_negative_stride(key) &&
           !has_negative_stride(value);
}

std::tuple<Tensor, Tensor> sdpa_math_kernel(
        const Tensor& query, const Tensor& key, const Tensor& value,
        const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
        const std::optional<Tensor>& dropout_mask, std::optional<double> scale,
        bool enable_gqa) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_scaled_dot_product_attention_math",
                                    sig::_scaled_dot_product_attention_math>::call(
            query, key, value, attn_mask, dropout_p, is_causal, dropout_mask,
            scale, enable_gqa);
    };
    if (!sdpa_forward_native(query, key, value, attn_mask, dropout_p, is_causal,
                             dropout_mask, enable_gqa)) {
        return host();
    }
    const double s =
        scale.has_value() ? *scale
                          : 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    const double sqrt_s = std::sqrt(std::abs(s));
    Tensor q_scaled = query.mul(Scalar(s < 0 ? -sqrt_s : sqrt_s));
    Tensor k_scaled = key.transpose(-2, -1).mul(Scalar(sqrt_s));
    Tensor scores = q_scaled.matmul(k_scaled);
    if (!scores.device().is_privateuse1()) return host();
    Tensor probs = scores.softmax(-1);
    if (!probs.device().is_privateuse1()) return host();
    Tensor out = probs.matmul(value);
    if (!out.device().is_privateuse1()) return host();
    return std::make_tuple(out, probs);
}

// The math form's backward: the value gradient reads the probabilities, the
// score gradient subtracts the row-softmax projection, and the query/key
// gradients contract the score gradient with the partner operand.
std::tuple<Tensor, Tensor, Tensor> sdpa_backward_kernel(
        const Tensor& grad_output, const Tensor& query, const Tensor& key,
        const Tensor& value, const std::optional<Tensor>& attn_mask,
        double dropout_p, bool is_causal, std::optional<double> scale,
        bool enable_gqa) {
    auto host = [&] {
        return cpu_fallback::Kernel<"scaled_dot_product_attention_backward",
                                    sig::scaled_dot_product_attention_backward>::call(
            grad_output, query, key, value, attn_mask, dropout_p, is_causal,
            scale, enable_gqa);
    };
    if (!sdpa_forward_native(query, key, value, attn_mask, dropout_p, is_causal,
                             std::nullopt, enable_gqa) ||
        !on_device(grad_output) || grad_output.dtype() != query.dtype()) {
        return host();
    }
    const double s =
        scale.has_value() ? *scale
                          : 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    Tensor q_scaled = query.mul(Scalar(s));
    Tensor scores = q_scaled.matmul(key.transpose(-2, -1));
    if (!scores.device().is_privateuse1()) return host();
    Tensor probs = scores.softmax(-1);
    if (!probs.device().is_privateuse1()) return host();
    Tensor d_probs = grad_output.matmul(value.transpose(-2, -1));
    if (!d_probs.device().is_privateuse1()) return host();
    Tensor d_value = probs.transpose(-2, -1).matmul(grad_output);
    if (!d_value.device().is_privateuse1()) return host();
    Tensor row = d_probs.mul(probs).sum({-1}, /*keepdim=*/true);
    if (!row.device().is_privateuse1()) return host();
    Tensor d_scores = probs.mul(d_probs.sub(row));
    if (!d_scores.device().is_privateuse1()) return host();
    Tensor d_query = d_scores.matmul(key).mul(Scalar(s));
    Tensor d_key = d_scores.transpose(-2, -1).matmul(q_scaled);
    if (!d_query.device().is_privateuse1() || !d_key.device().is_privateuse1()) {
        return host();
    }
    return std::make_tuple(d_query, d_key, d_value);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUAttentionKernels) {
    m.impl("rotary_embedding",
           static_cast<sig::rotary_embedding*>(&rotary_embedding_kernel));
    m.impl("rotary_embedding_backward",
           static_cast<sig::rotary_embedding_backward*>(
               &rotary_embedding_backward_kernel));
    m.impl("fused_rope", static_cast<sig::fused_rope*>(&fused_rope_kernel));
    m.impl("_transform_bias_rescale_qkv",
           static_cast<sig::_transform_bias_rescale_qkv*>(
               &transform_bias_rescale_qkv_kernel));
    m.impl("_scaled_dot_product_attention_math",
           static_cast<sig::_scaled_dot_product_attention_math*>(
               &sdpa_math_kernel));
    m.impl("scaled_dot_product_attention_backward",
           static_cast<sig::scaled_dot_product_attention_backward*>(
               &sdpa_backward_kernel));
}

} // namespace npu
} // namespace tensorplay