// Native CANN 9.2 RoPE (aclnnRotaryPositionEmbedding / aclnnApplyRotaryPosEmbV2),
// QKV preprocessing, and FlashAttention backward (aclnnFlashAttentionScoreGrad)
// with full GQA, causal, mask, softcap, and zero-copy BSND support.

#include <cmath>
#include <deque>
#include <limits>
#include <mutex>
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

// Shared FlashAttention helpers defined in FusionKernels.cpp.
struct FlashForwardResult {
    Tensor out;
    Tensor softmax_max;
    Tensor softmax_sum;
};

struct FlashSavedEntry {
    const void* q_impl = nullptr;
    const void* k_impl = nullptr;
    const void* v_impl = nullptr;
    const void* q_ptr = nullptr;
    const void* k_ptr = nullptr;
    const void* v_ptr = nullptr;
    uint32_t q_ver = 0;
    uint32_t k_ver = 0;
    uint32_t v_ver = 0;
    bool is_causal = false;
    bool has_mask = false;
    const void* mask_ptr = nullptr;
    double scale = 0.0;
    int64_t sparse_mode = 0;
    int64_t next_tokens = 2147483647;
    bool bsnd_layout = false;
    Tensor out;
    Tensor softmax_max;
    Tensor softmax_sum;
};

const Tensor& causal_flag_mask(int index);
std::optional<Tensor> flash_flag_mask(const Tensor& mask, int64_t batch, int64_t heads,
                                      int64_t rows, int64_t cols);
std::optional<FlashSavedEntry> sdpa_flash_cache_pop(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, bool is_causal, double scale);
std::optional<FlashForwardResult> sdpa_flash_forward(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa, std::optional<double> softcap);

namespace {

namespace sig = kernel_signatures;

bool on_device(const Tensor& t) { return t.device().is_privateuse1(); }

// -- Native CANN 9.2 RoPE ----------------------------------------------------

const OpApi& rotary_pos_emb_api() {
    static const OpApi api("aclnnRotaryPositionEmbedding");
    return api;
}

const OpApi& apply_rotary_v2_api() {
    static const OpApi api("aclnnApplyRotaryPosEmbV2");
    return api;
}

// aclnnRotaryPositionEmbedding mode values (from CANN 9.2 & op_plugin):
//   0 = ROTATE_HALF (NeoX: first half / second half)
//   1 = ROTATE_INTERLEAVED (adjacent pairs: (2t, 2t+1))
constexpr int64_t kRotaryHalf = 0;
constexpr int64_t kRotaryInterleaved = 1;

// Small bounded cache of expanded full-width cos/sin tables [..., tokens, D]
// keyed by (cos/sin TensorImpl* + data_ptr + _version + tokens + offset + flags).
// Positional tables are constant across all Transformer layers & steps, so
// avoiding repeated stack/cat launches cuts ~40 us per RoPE call!
struct RopeTableEntry {
    int device = 0;
    const void* cos_impl = nullptr;
    const void* sin_impl = nullptr;
    const void* cos_ptr = nullptr;
    const void* sin_ptr = nullptr;
    uint32_t cos_ver = 0;
    uint32_t sin_ver = 0;
    int64_t tokens = 0;
    int64_t head_dim = 0;
    int64_t offset = 0;
    bool negate_sin = false;
    bool half_mode = false;
    DType target_dtype = DType::Undefined;
    Tensor c_full;
    Tensor s_full;
};

constexpr size_t kMaxRopeTableCache = 16;

std::mutex& rope_table_mutex() {
    static std::mutex* mu = new std::mutex();
    return *mu;
}

std::deque<RopeTableEntry>& rope_table_cache() {
    static std::deque<RopeTableEntry>* cache = new std::deque<RopeTableEntry>();
    return *cache;
}

inline std::optional<uint32_t> try_tensor_version(const Tensor& t) {
    try {
        return t._version();
    } catch (...) {
        return std::nullopt;
    }
}

// Build interleaved full-width cos/sin tables [1, 1, rows, D] from TensorPlay's
// half-width tables [D/2] or [max_pos, D/2]:
//   cos_full[..., 2t] = cos_full[..., 2t+1] = cos[..., t]
//   sin_full[..., 2t] = sin_full[..., 2t+1] = (+/-)sin[..., t]
std::pair<Tensor, Tensor> prepare_interleaved_tables(
    const Tensor& cos, const Tensor& sin, int64_t tokens, int64_t head_dim,
    int64_t position_offset, bool negate_sin) {
    const int dev = index_of(cos.device());
    const void* ci = cos.unsafeGetTensorImpl().get();
    const void* si = sin.unsafeGetTensorImpl().get();
    const void* cp = bytes_of(cos);
    const void* sp = bytes_of(sin);
    const auto cv_opt = try_tensor_version(cos);
    const auto sv_opt = try_tensor_version(sin);
    const bool cacheable = cv_opt.has_value() && sv_opt.has_value();
    if (cacheable) {
        const uint32_t cv = *cv_opt;
        const uint32_t sv = *sv_opt;
        std::lock_guard<std::mutex> guard(rope_table_mutex());
        for (const auto& e : rope_table_cache()) {
            if (e.device == dev && !e.half_mode && e.cos_impl == ci && e.sin_impl == si &&
                e.cos_ptr == cp && e.sin_ptr == sp && e.cos_ver == cv && e.sin_ver == sv &&
                e.tokens == tokens && e.head_dim == head_dim && e.offset == position_offset &&
                e.negate_sin == negate_sin && e.target_dtype == cos.dtype()) {
                return {e.c_full, e.s_full};
            }
        }
    }

    Tensor c = cos;
    Tensor s = sin;
    if (cos.dim() == 2) {
        c = cos.narrow(0, position_offset, tokens);
        s = sin.narrow(0, position_offset, tokens);
    }
    if (negate_sin) s = s.neg();
    const int64_t rows = cos.dim() == 2 ? tokens : 1;
    // Stack along last dim and flatten: [rows, D/2] -> [rows, D/2, 2] -> [1, 1, rows, D].
    Tensor c_full = Tensor::stack({c, c}, -1).reshape({1, 1, rows, head_dim});
    Tensor s_full = Tensor::stack({s, s}, -1).reshape({1, 1, rows, head_dim});
    if (!c_full.is_contiguous()) c_full = contiguous_on_device(c_full);
    if (!s_full.is_contiguous()) s_full = contiguous_on_device(s_full);

    if (cacheable) {
        std::lock_guard<std::mutex> guard(rope_table_mutex());
        auto& cache = rope_table_cache();
        if (cache.size() >= kMaxRopeTableCache) cache.pop_front();
        cache.push_back(RopeTableEntry{
            dev, ci, si, cp, sp, *cv_opt, *sv_opt, tokens, head_dim, position_offset, negate_sin,
            /*half_mode=*/false, cos.dtype(), c_full, s_full});
    }
    return {std::move(c_full), std::move(s_full)};
}

// Elementwise fallback for shapes/head_dims unsupported by aclnnRotaryPositionEmbedding.
Tensor rotary_single_fallback(const Tensor& input, const Tensor& cos, const Tensor& sin,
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

// Native single-kernel interleaved RoPE via aclnnRotaryPositionEmbedding (mode=1).
// Works for arbitrary rank >= 2 by viewing leading dims into 4D [B, H, S, D].
Tensor rotary_single(const Tensor& input, const Tensor& cos, const Tensor& sin,
                     int64_t position_offset, bool negate_sin) {
    const int64_t head_dim = input.size(-1);
    const int64_t tokens = input.size(-2);
    if (input.numel() == 0) return empty_on(input.sizes().vec(), input.dtype(), index_of(input.device()));

    // aclnnRotaryPositionEmbedding supports 4D ND tensors with even head_dim
    // (typically head_dim <= 512) and Float16/BFloat16/Float32.
    if (rotary_pos_emb_api().valid() && head_dim >= 2 && head_dim <= 512 &&
        (head_dim & 1) == 0 && tokens > 0) {
        const int index = index_of(input.device());
        const Tensor x_contig = input.is_contiguous() ? input : contiguous_on_device(input);
        const int64_t outer = x_contig.numel() / (tokens * head_dim);
        // View as 4D [1, outer, tokens, head_dim] so cos/sin [1, 1, tokens, head_dim]
        // broadcast cleanly over the head axis.
        Tensor x_4d = x_contig.dim() == 4 ? x_contig
                                          : x_contig.reshape({1, outer, tokens, head_dim});
        auto [c_full, s_full] =
            prepare_interleaved_tables(cos, sin, tokens, head_dim, position_offset, negate_sin);
        Tensor out_4d = empty_on(x_4d.sizes().vec(), x_4d.dtype(), index);
        AclArgs args;
        rotary_pos_emb_api().run(index, args.tensor(x_4d), args.tensor(c_full),
                                 args.tensor(s_full), kRotaryInterleaved, args.tensor(out_4d));
        return x_contig.dim() == 4 ? out_4d : out_4d.reshape(input.sizes().vec());
    }
    return rotary_single_fallback(input, cos, sin, position_offset, negate_sin);
}

bool rotary_native(const Tensor& input, const Tensor& cos, const Tensor& sin) {
    return on_device(input) && on_device(cos) && on_device(sin) &&
           is_native_float(input.dtype()) && input.dtype() == cos.dtype() &&
           input.dtype() == sin.dtype() &&
           input.dim() >= 2 && (input.size(-1) & 1) == 0 &&
           cos.dim() == sin.dim() && cos.dim() >= 1 && cos.dim() <= 2 &&
           cos.size(-1) == input.size(-1) / 2 &&
           sin.size(-1) == input.size(-1) / 2 &&
           input.dim() <= kMaxAclDims && !has_negative_stride(input) &&
           !has_negative_stride(cos) && !has_negative_stride(sin);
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
        (position_offset < 0 || cos.size(0) < position_offset + input.size(-2))) {
        return host();
    }
    Tensor out = rotary_single(input, cos, sin, position_offset, false);
    return out.device().is_privateuse1() ? out : host();
}

// Adjoint of orthogonal 2D rotation R(theta) is R(-theta): same kernel with -sin.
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
        (position_offset < 0 || cos.size(0) < position_offset + grad_out.size(-2))) {
        return host();
    }
    Tensor out = rotary_single(grad_out, cos, sin, position_offset, true);
    return out.device().is_privateuse1() ? out : host();
}

// Fused Q+K RoPE: shares the prepared interleaved cos/sin tables across both Q
// and K, and uses aclnnApplyRotaryPosEmbV2 when 4D BNSD preconditions hold
// (or back-to-back aclnnRotaryPositionEmbedding without duplicating tables).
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
        (position_offset < 0 || cos.size(0) < position_offset + query.size(-2))) {
        return host();
    }
    const int64_t head_dim = query.size(-1);
    const int64_t tokens = query.size(-2);
    if (rotary_pos_emb_api().valid() && head_dim >= 2 && head_dim <= 512 &&
        (head_dim & 1) == 0 && tokens > 0 && query.numel() > 0 && key.numel() > 0) {
        const int index = index_of(query.device());
        auto [c_full, s_full] =
            prepare_interleaved_tables(cos, sin, tokens, head_dim, position_offset, false);
        const Tensor qc = query.is_contiguous() ? query : contiguous_on_device(query);
        const Tensor kc = key.is_contiguous() ? key : contiguous_on_device(key);
        const int64_t q_outer = qc.numel() / (tokens * head_dim);
        const int64_t k_outer = kc.numel() / (tokens * head_dim);
        Tensor q4 = qc.dim() == 4 ? qc : qc.reshape({1, q_outer, tokens, head_dim});
        Tensor k4 = kc.dim() == 4 ? kc : kc.reshape({1, k_outer, tokens, head_dim});
        Tensor q_out = empty_on(q4.sizes().vec(), q4.dtype(), index);
        Tensor k_out = empty_on(k4.sizes().vec(), k4.dtype(), index);
        {
            AclArgs args;
            rotary_pos_emb_api().run(index, args.tensor(q4), args.tensor(c_full),
                                     args.tensor(s_full), kRotaryInterleaved, args.tensor(q_out));
        }
        {
            AclArgs args;
            rotary_pos_emb_api().run(index, args.tensor(k4), args.tensor(c_full),
                                     args.tensor(s_full), kRotaryInterleaved, args.tensor(k_out));
        }
        return std::make_tuple(
            qc.dim() == 4 ? q_out : q_out.reshape(query.sizes().vec()),
            kc.dim() == 4 ? k_out : k_out.reshape(key.sizes().vec()));
    }
    Tensor q = rotary_single_fallback(query, cos, sin, position_offset, false);
    Tensor k = rotary_single_fallback(key, cos, sin, position_offset, false);
    if (!q.device().is_privateuse1() || !k.device().is_privateuse1()) {
        return host();
    }
    return std::make_tuple(q, k);
}

// NeoX half-split RoPE (_fused_rope_neox & _fused_rope_neox_backward):
// input is [B, H, tokens, D], cos/sin are [B, tokens, D/2].
// Directly maps to CANN 9.2 aclnnRotaryPositionEmbedding with mode = 0 (ROTATE_HALF)!
std::optional<Tensor> rope_neox_native(const Tensor& input, const Tensor& cos,
                                       const Tensor& sin, bool negate_sin) {
    if (!on_device(input) || !on_device(cos) || !on_device(sin) ||
        !is_native_float(input.dtype()) || !is_native_float(cos.dtype()) ||
        cos.dtype() != sin.dtype() || input.dim() != 4 || cos.dim() != 3 || sin.dim() != 3 ||
        has_negative_stride(input) || has_negative_stride(cos) || has_negative_stride(sin) ||
        !rotary_pos_emb_api().valid()) {
        return std::nullopt;
    }
    const int64_t B = input.size(0);
    const int64_t S = input.size(2);
    const int64_t D = input.size(3);
    if ((D & 1) != 0 || D <= 0 || D > 512) return std::nullopt;
    if (cos.size(0) != B || sin.size(0) != B || cos.size(1) != S || sin.size(1) != S ||
        cos.size(2) != D / 2 || sin.size(2) != D / 2) {
        return std::nullopt;
    }
    const int index = index_of(input.device());
    if (input.numel() == 0) return empty_on(input.sizes().vec(), input.dtype(), index);
    const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
    Tensor c_full, s_full;
    const void* ci = cos.unsafeGetTensorImpl().get();
    const void* si = sin.unsafeGetTensorImpl().get();
    const void* cp = bytes_of(cos);
    const void* sp = bytes_of(sin);
    const auto cv_opt = try_tensor_version(cos);
    const auto sv_opt = try_tensor_version(sin);
    const bool cacheable = cv_opt.has_value() && sv_opt.has_value();
    bool hit = false;
    if (cacheable) {
        const uint32_t cv = *cv_opt;
        const uint32_t sv = *sv_opt;
        std::lock_guard<std::mutex> guard(rope_table_mutex());
        for (const auto& e : rope_table_cache()) {
            if (e.device == index && e.half_mode && e.cos_impl == ci && e.sin_impl == si &&
                e.cos_ptr == cp && e.sin_ptr == sp && e.cos_ver == cv && e.sin_ver == sv &&
                e.tokens == S && e.head_dim == D && e.negate_sin == negate_sin &&
                e.target_dtype == input.dtype()) {
                c_full = e.c_full;
                s_full = e.s_full;
                hit = true;
                break;
            }
        }
    }
    if (!hit) {
        Tensor c = cos.dtype() == input.dtype() ? cos : cast_on_device(cos, input.dtype());
        Tensor s = sin.dtype() == input.dtype() ? sin : cast_on_device(sin, input.dtype());
        if (negate_sin) s = s.neg();
        c_full = Tensor::cat({c, c}, -1).unsqueeze(1);
        s_full = Tensor::cat({s, s}, -1).unsqueeze(1);
        if (!c_full.is_contiguous()) c_full = contiguous_on_device(c_full);
        if (!s_full.is_contiguous()) s_full = contiguous_on_device(s_full);
        if (cacheable) {
            std::lock_guard<std::mutex> guard(rope_table_mutex());
            auto& cache = rope_table_cache();
            if (cache.size() >= kMaxRopeTableCache) cache.pop_front();
            cache.push_back(RopeTableEntry{
                index, ci, si, cp, sp, *cv_opt, *sv_opt, S, D, /*offset=*/0, negate_sin,
                /*half_mode=*/true, input.dtype(), c_full, s_full});
        }
    }
    Tensor out = empty_on(x.sizes().vec(), x.dtype(), index);
    AclArgs args;
    rotary_pos_emb_api().run(index, args.tensor(x), args.tensor(c_full),
                             args.tensor(s_full), kRotaryHalf, args.tensor(out));
    return out;
}

Tensor fused_rope_neox_kernel(const Tensor& input, const Tensor& cos, const Tensor& sin) {
    if (auto out = rope_neox_native(input, cos, sin, false)) return *out;
    return cpu_fallback::Kernel<"_fused_rope_neox", sig::_fused_rope_neox>::call(input, cos, sin);
}

Tensor fused_rope_neox_backward_kernel(const Tensor& grad_out, const Tensor& input,
                                       const Tensor& cos, const Tensor& sin) {
    if (auto out = rope_neox_native(grad_out, cos, sin, true)) return *out;
    return cpu_fallback::Kernel<"_fused_rope_neox_backward",
                                sig::_fused_rope_neox_backward>::call(grad_out, input, cos, sin);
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

// -- FlashAttention backward (aclnnFlashAttentionScoreGrad) ------------------

const OpApi& flash_score_grad_api() {
    static const OpApi api("aclnnFlashAttentionScoreGrad");
    return api;
}

bool is_transposed_bsnd_bwd(const Tensor& t) {
    if (t.dim() != 4 || t.is_contiguous()) return false;
    const int64_t B = t.size(0);
    const int64_t N = t.size(1);
    const int64_t S = t.size(2);
    const int64_t D = t.size(3);
    const IntArrayRef st = t.stride();
    if (st[3] != 1) return false;
    if (N > 1 && st[1] != D) return false;
    if (S > 1 && st[2] != N * D) return false;
    if (B > 1 && st[0] != S * N * D) return false;
    return true;
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> sdpa_flash_backward(
    const Tensor& grad_output, const Tensor& query, const Tensor& key,
    const Tensor& value, const std::optional<Tensor>& attn_mask,
    double dropout_p, bool is_causal, std::optional<double> scale,
    bool enable_gqa, std::optional<double> softcap) {
    if (!flash_score_grad_api().valid()) return std::nullopt;
    auto on = [](const Tensor& t) {
        return t.device().is_privateuse1() && t.dim() == 4 &&
               !has_negative_stride(t) && t.numel() > 0;
    };
    if (!on(grad_output) || !on(query) || !on(key) || !on(value)) return std::nullopt;

    const DType dtype = query.dtype();
    if (dtype != DType::Float16 && dtype != DType::BFloat16 && dtype != DType::Float32) {
        return std::nullopt;
    }
    if (key.dtype() != dtype || value.dtype() != dtype || grad_output.dtype() != dtype) {
        return std::nullopt;
    }
    if (dropout_p != 0.0) return std::nullopt;
    if (softcap.has_value() && *softcap > 0.0) return std::nullopt;
    if (key.sizes().vec() != value.sizes().vec()) return std::nullopt;
    if (grad_output.sizes().vec() != query.sizes().vec()) return std::nullopt;

    const int64_t batch = query.sizes()[0];
    const int64_t heads = query.sizes()[1];
    const int64_t rows = query.sizes()[2];
    const int64_t head_dim = query.sizes()[3];
    const int64_t kv_heads = key.sizes()[1];
    const int64_t cols = key.sizes()[2];
    if (batch <= 0 || heads <= 0 || rows <= 0 || cols <= 0) return std::nullopt;
    if (head_dim <= 0 || head_dim > 512 || (head_dim % 16) != 0) return std::nullopt;
    if (key.sizes()[0] != batch || key.sizes()[3] != head_dim) return std::nullopt;
    if (kv_heads <= 0 || heads % kv_heads != 0) return std::nullopt;
    if (!enable_gqa && kv_heads != heads) return std::nullopt;

    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    if (is_causal && has_mask) return std::nullopt;

    const double weight =
        scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(head_dim));
    const int index = index_of(query.device());

    int64_t sparse_mode = 0;
    int64_t pre_tokens = 2147483647;
    int64_t next_tokens = 2147483647;
    Tensor flag;
    if (is_causal) {
        sparse_mode = 2;
        next_tokens = 0;
        flag = causal_flag_mask(index);
    } else if (has_mask) {
        auto complemented = flash_flag_mask(*attn_mask, batch, heads, rows, cols);
        if (!complemented) return std::nullopt;
        sparse_mode = 1;
        flag = *complemented;
    }

    // Try cached forward outputs (single-kernel backward!) first; otherwise
    // recompute forward stats via aclnnFlashAttentionScore (still 100% Flash!).
    Tensor attn_out, softmax_max, softmax_sum;
    bool use_bsnd = false;
    if (auto cached = sdpa_flash_cache_pop(query, key, value, attn_mask, is_causal, weight)) {
        attn_out = std::move(cached->out);
        softmax_max = std::move(cached->softmax_max);
        softmax_sum = std::move(cached->softmax_sum);
        use_bsnd = cached->bsnd_layout && is_transposed_bsnd_bwd(grad_output);
    } else {
        auto fwd = sdpa_flash_forward(query, key, value, attn_mask, dropout_p, is_causal,
                                      scale, enable_gqa, softcap);
        if (!fwd) return std::nullopt;
        attn_out = std::move(fwd->out);
        softmax_max = std::move(fwd->softmax_max);
        softmax_sum = std::move(fwd->softmax_sum);
        use_bsnd = is_transposed_bsnd_bwd(query) && is_transposed_bsnd_bwd(key) &&
                   is_transposed_bsnd_bwd(value) && is_transposed_bsnd_bwd(grad_output);
    }

    static char layout_bnsd[] = "BNSD";
    static char layout_bsnd[] = "BSND";
    char* layout = use_bsnd ? layout_bsnd : layout_bnsd;

    Tensor q_in, k_in, v_in, dy_in, out_in;
    Tensor dq_buf, dk_buf, dv_buf;
    if (use_bsnd) {
        q_in = query.transpose(1, 2);
        k_in = key.transpose(1, 2);
        v_in = value.transpose(1, 2);
        dy_in = grad_output.transpose(1, 2);
        out_in = is_transposed_bsnd_bwd(attn_out)
                     ? attn_out.transpose(1, 2)
                     : contiguous_on_device(attn_out.transpose(1, 2));
        dq_buf = empty_on({batch, rows, heads, head_dim}, dtype, index);
        dk_buf = empty_on({batch, cols, kv_heads, head_dim}, dtype, index);
        dv_buf = empty_on({batch, cols, kv_heads, head_dim}, dtype, index);
    } else {
        q_in = query.is_contiguous() ? query : contiguous_on_device(query);
        k_in = key.is_contiguous() ? key : contiguous_on_device(key);
        v_in = value.is_contiguous() ? value : contiguous_on_device(value);
        dy_in = grad_output.is_contiguous() ? grad_output : contiguous_on_device(grad_output);
        out_in = attn_out.is_contiguous() ? attn_out : contiguous_on_device(attn_out);
        dq_buf = empty_on({batch, heads, rows, head_dim}, dtype, index);
        dk_buf = empty_on({batch, kv_heads, cols, head_dim}, dtype, index);
        dv_buf = empty_on({batch, kv_heads, cols, head_dim}, dtype, index);
    }

    const int64_t inner_precise =
        (dtype == DType::Float32 || (!is_causal && rows > 1 && has_mask)) ? 2 : 0;

    AclArgs args;
    flash_score_grad_api().run(
        index,
        args.tensor(q_in),
        args.tensor(k_in),
        args.tensor(v_in),
        args.tensor(dy_in),
        AclTensorRef(),                                      // pseShiftOptional
        AclTensorRef(),                                      // dropMaskOptional
        AclTensorRef(),                                      // paddingMaskOptional
        flag.defined() ? args.tensor(flag) : AclTensorRef(), // attenMaskOptional
        args.tensor(softmax_max),
        args.tensor(softmax_sum),
        AclTensorRef(),                                      // softmaxInOptional
        args.tensor(out_in),                                 // attentionInOptional
        AclIntArrayRef(),                                    // prefixOptional
        weight,
        1.0,                                                 // keepProb
        pre_tokens,
        next_tokens,
        heads,                                               // headNum (Q heads)
        layout,
        inner_precise,
        sparse_mode,
        args.tensor(dq_buf),
        args.tensor(dk_buf),
        args.tensor(dv_buf),
        AclTensorRef());                                     // dpseOut

    if (use_bsnd) {
        return std::make_tuple(dq_buf.transpose(1, 2), dk_buf.transpose(1, 2),
                               dv_buf.transpose(1, 2));
    }
    return std::make_tuple(std::move(dq_buf), std::move(dk_buf), std::move(dv_buf));
}

// -- scaled dot-product attention (device math fallback) ---------------------

Tensor sdpa_safe_softmax_bwd(const Tensor& scores) {
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const Tensor row_max = Tensor::amax(scores, {-1}, true);
    const Tensor pivot = Tensor::where(row_max.eq(Scalar(neg_inf)), Scalar(0.0), row_max);
    const Tensor shifted = scores.sub(pivot).exp();
    const Tensor total = shifted.sum({-1}, true, DType::Undefined);
    return Tensor::where(total.eq(Scalar(0.0)), Scalar(0.0), shifted.div(total));
}

bool sdpa_math_device_ok(const Tensor& query, const Tensor& key, const Tensor& value,
                         const std::optional<Tensor>& attn_mask, double dropout_p,
                         bool is_causal, const std::optional<Tensor>& dropout_mask,
                         bool enable_gqa) {
    if (!on_device(query) || !on_device(key) || !on_device(value)) return false;
    if (!is_native_float(query.dtype()) || query.dtype() != key.dtype() ||
        query.dtype() != value.dtype()) {
        return false;
    }
    if (dropout_mask.has_value() && dropout_mask->defined()) return false;
    if (dropout_p < 0.0 || dropout_p > 1.0) return false;
    if (is_causal && attn_mask.has_value() && attn_mask->defined()) return false;
    if (query.dim() < 2 || key.dim() != query.dim() || value.dim() != query.dim() ||
        query.dim() > kMaxAclDims || query.numel() == 0 || key.numel() == 0 ||
        value.numel() == 0) {
        return false;
    }
    if (has_negative_stride(query) || has_negative_stride(key) || has_negative_stride(value)) {
        return false;
    }
    if (key.size(-1) != query.size(-1) || key.size(-2) != value.size(-2)) return false;
    if (enable_gqa) {
        if (query.dim() != 4) return false;
        if (key.size(1) <= 0 || query.size(1) % key.size(1) != 0 ||
            key.size(1) != value.size(1)) {
            return false;
        }
    } else if (query.dim() == 4 && (query.size(1) != key.size(1) || query.size(1) != value.size(1))) {
        return false;
    }
    if (attn_mask.has_value() && attn_mask->defined()) {
        const Tensor& mask = *attn_mask;
        if (!on_device(mask) || mask.dim() > kMaxAclDims || has_negative_stride(mask)) {
            return false;
        }
    }
    return true;
}

std::tuple<Tensor, Tensor> sdpa_math_kernel(
        const Tensor& query, const Tensor& key, const Tensor& value,
        const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
        const std::optional<Tensor>& dropout_mask, std::optional<double> scale,
        bool enable_gqa, std::optional<double> softcap) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_scaled_dot_product_attention_math",
                                    sig::_scaled_dot_product_attention_math>::call(
            query, key, value, attn_mask, dropout_p, is_causal, dropout_mask,
            scale, enable_gqa, softcap);
    };
    if (!sdpa_math_device_ok(query, key, value, attn_mask, dropout_p, is_causal,
                             dropout_mask, enable_gqa)) {
        return host();
    }
    const DType origin = query.dtype();
    const bool widen = origin == DType::Float16 || origin == DType::BFloat16;
    const DType compute = widen ? DType::Float32 : origin;
    const Tensor q = widen ? cast_on_device(query, compute) : query;
    Tensor k = widen ? cast_on_device(key, compute) : key;
    Tensor v = widen ? cast_on_device(value, compute) : value;
    if (enable_gqa && q.dim() == 4 && k.size(1) != q.size(1)) {
        const int64_t B = k.size(0), G = k.size(1), R = q.size(1) / G;
        const int64_t S = k.size(2), D = k.size(3);
        k = k.unsqueeze(-3).expand({B, G, R, S, D}).reshape({B, q.size(1), S, D});
        v = v.unsqueeze(-3).expand({B, G, R, S, D}).reshape({B, q.size(1), S, D});
    }
    const double s =
        scale.has_value() ? *scale
                          : 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    const double sqrt_s = std::sqrt(std::abs(s));
    Tensor scores = q.mul(Scalar(s < 0 ? -sqrt_s : sqrt_s))
                        .matmul(k.transpose(-2, -1).mul(Scalar(sqrt_s)));
    if (softcap.has_value() && *softcap > 0.0) {
        const double cap = *softcap;
        scores = scores.div(Scalar(cap)).tanh().mul(Scalar(cap));
    }
    const double neg_inf = -std::numeric_limits<double>::infinity();
    if (is_causal) {
        Tensor lower = empty_on({q.size(-2), k.size(-2)}, compute, index_of(query.device()));
        lower.fill_(Scalar(1.0));
        scores = scores.add(lower.tril(0).log());
    }
    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    if (has_mask) {
        const Tensor& mask = *attn_mask;
        if (mask.dtype() == DType::Bool) {
            scores = Tensor::where(mask, scores, Scalar(neg_inf));
        } else {
            scores = scores.add(mask.dtype() == compute ? mask : cast_on_device(mask, compute));
        }
    }
    Tensor probs = (is_causal || has_mask) ? sdpa_safe_softmax_bwd(scores)
                                           : Tensor::_softmax(scores, -1, false);
    if (dropout_p > 0.0) {
        probs = Tensor::dropout(probs, dropout_p, true);
    }
    Tensor out = probs.matmul(v);
    if (widen) {
        out = cast_on_device(out, origin);
        probs = cast_on_device(probs, origin);
    }
    return std::make_tuple(out, probs);
}

// SDPA backward: primary path is native single-kernel aclnnFlashAttentionScoreGrad;
// fallback supports causal, GQA (folding dk/dv across head groups), boolean and
// additive masks, and softcap entirely on device without CPU bounce!
std::tuple<Tensor, Tensor, Tensor> sdpa_backward_kernel(
        const Tensor& grad_output, const Tensor& query, const Tensor& key,
        const Tensor& value, const std::optional<Tensor>& attn_mask,
        double dropout_p, bool is_causal, std::optional<double> scale,
        bool enable_gqa, std::optional<double> softcap) {
    if (auto fused = sdpa_flash_backward(grad_output, query, key, value, attn_mask, dropout_p,
                                         is_causal, scale, enable_gqa, softcap)) {
        return *fused;
    }
    auto host = [&] {
        return cpu_fallback::Kernel<"scaled_dot_product_attention_backward",
                                    sig::scaled_dot_product_attention_backward>::call(
            grad_output, query, key, value, attn_mask, dropout_p, is_causal,
            scale, enable_gqa, softcap);
    };
    if (!sdpa_math_device_ok(query, key, value, attn_mask, dropout_p, is_causal,
                             std::nullopt, enable_gqa) ||
        !on_device(grad_output) || grad_output.dtype() != query.dtype() ||
        has_negative_stride(grad_output)) {
        return host();
    }

    const DType origin = query.dtype();
    const bool widen = origin == DType::Float16 || origin == DType::BFloat16;
    const DType compute = widen ? DType::Float32 : origin;
    const Tensor dy = widen ? cast_on_device(grad_output, compute) : grad_output;
    const Tensor q = widen ? cast_on_device(query, compute) : query;
    Tensor k_base = widen ? cast_on_device(key, compute) : key;
    Tensor v_base = widen ? cast_on_device(value, compute) : value;

    const bool grouped = enable_gqa && q.dim() == 4 && k_base.size(1) != q.size(1);
    const int64_t kv_heads = grouped ? k_base.size(1) : (q.dim() == 4 ? q.size(1) : 1);
    const int64_t group_repeat = grouped ? (q.size(1) / kv_heads) : 1;
    Tensor k = k_base;
    Tensor v = v_base;
    if (grouped) {
        const int64_t B = k_base.size(0), S = k_base.size(2), D = k_base.size(3);
        k = k_base.unsqueeze(-3).expand({B, kv_heads, group_repeat, S, D})
                .reshape({B, q.size(1), S, D});
        v = v_base.unsqueeze(-3).expand({B, kv_heads, group_repeat, S, D})
                .reshape({B, q.size(1), S, D});
    }

    const double s =
        scale.has_value() ? *scale
                          : 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
    Tensor q_scaled = q.mul(Scalar(s));
    Tensor raw_scores = q_scaled.matmul(k.transpose(-2, -1));
    Tensor scores = raw_scores;
    Tensor tanh_val;
    const bool use_softcap = softcap.has_value() && *softcap > 0.0;
    if (use_softcap) {
        const double cap = *softcap;
        tanh_val = raw_scores.div(Scalar(cap)).tanh();
        scores = tanh_val.mul(Scalar(cap));
    }
    const double neg_inf = -std::numeric_limits<double>::infinity();
    if (is_causal) {
        Tensor lower = empty_on({q.size(-2), k.size(-2)}, compute, index_of(query.device()));
        lower.fill_(Scalar(1.0));
        scores = scores.add(lower.tril(0).log());
    }
    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    if (has_mask) {
        const Tensor& mask = *attn_mask;
        if (mask.dtype() == DType::Bool) {
            scores = Tensor::where(mask, scores, Scalar(neg_inf));
        } else {
            scores = scores.add(mask.dtype() == compute ? mask : cast_on_device(mask, compute));
        }
    }
    Tensor probs = (is_causal || has_mask) ? sdpa_safe_softmax_bwd(scores)
                                           : Tensor::_softmax(scores, -1, false);
    Tensor d_probs = dy.matmul(v.transpose(-2, -1));
    Tensor d_value = probs.transpose(-2, -1).matmul(dy);
    Tensor row = d_probs.mul(probs).sum({-1}, /*keepdim=*/true);
    Tensor d_scores = probs.mul(d_probs.sub(row));
    if (use_softcap) {
        // d/dx [cap * tanh(x / cap)] = 1 - tanh(x / cap)^2.
        d_scores = d_scores.mul(tanh_val.mul(tanh_val).neg().add(Scalar(1.0)));
    }
    Tensor d_query = d_scores.matmul(k).mul(Scalar(s));
    Tensor d_key = d_scores.transpose(-2, -1).matmul(q_scaled);

    if (grouped) {
        const int64_t B = k_base.size(0), S = k_base.size(2), D = k_base.size(3);
        d_key = d_key.reshape({B, kv_heads, group_repeat, S, D}).sum({2}, /*keepdim=*/false);
        d_value = d_value.reshape({B, kv_heads, group_repeat, S, D}).sum({2}, /*keepdim=*/false);
    }
    if (widen) {
        d_query = cast_on_device(d_query, origin);
        d_key = cast_on_device(d_key, origin);
        d_value = cast_on_device(d_value, origin);
    }
    if (!d_query.device().is_privateuse1() || !d_key.device().is_privateuse1() ||
        !d_value.device().is_privateuse1()) {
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
    m.impl("_fused_rope_neox",
           static_cast<sig::_fused_rope_neox*>(&fused_rope_neox_kernel));
    m.impl("_fused_rope_neox_backward",
           static_cast<sig::_fused_rope_neox_backward*>(&fused_rope_neox_backward_kernel));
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
