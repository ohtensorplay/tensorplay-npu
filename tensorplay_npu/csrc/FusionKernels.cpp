// Fused Transformer and LLM operators through the CANN 9.2 Ascend operator
// library: add_relu, add_rms_norm, add_layer_norm, FlashAttention forward
// (aclnnFlashAttentionScore + aclnnFusedInferAttentionScoreV5 +
// aclnnPromptFlashAttentionV3), and SwiGLU forward/backward (aclnnSwiGlu /
// aclnnSwiGluGrad).

#include <array>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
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

// Shared FlashAttention helpers consumed by AttentionKernels.cpp for
// single-kernel aclnnFlashAttentionScoreGrad backward.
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

bool trailing_dims_match(const std::vector<int64_t>& shape, const Tensor& param) {
    if (param.dim() <= 0 || static_cast<size_t>(param.dim()) > shape.size()) return false;
    const size_t offset = shape.size() - static_cast<size_t>(param.dim());
    for (int64_t i = 0; i < param.dim(); ++i) {
        if (shape[offset + static_cast<size_t>(i)] != param.sizes()[static_cast<size_t>(i)]) {
            return false;
        }
    }
    return true;
}

std::vector<int64_t> norm_stats_shape(const std::vector<int64_t>& shape, int64_t param_ndim) {
    std::vector<int64_t> stats = shape;
    const size_t offset = shape.size() - static_cast<size_t>(param_ndim);
    for (size_t i = offset; i < shape.size(); ++i) stats[i] = 1;
    return stats;
}

} // namespace

// Native fused Add + RMSNorm: returns (y, rstd, x_out) where x_out = self + other
// and y = rms_norm(x_out, gamma, epsilon).  Falls back to device composition
// (never add_relu!) when aclnnAddRmsNorm preconditions are not met.
std::tuple<Tensor, Tensor, Tensor> add_rms_norm_npu(const Tensor& self, const Tensor& other,
                                                    const Tensor& gamma, double epsilon) {
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    const bool native = self.device().is_privateuse1() && other.device().is_privateuse1() &&
                        gamma.device().is_privateuse1() && is_native_float(self.dtype()) &&
                        self.dtype() == other.dtype() && self.dtype() == gamma.dtype() &&
                        !shape.empty() && shape.size() <= static_cast<size_t>(kMaxAclDims) &&
                        trailing_dims_match(shape, gamma) &&
                        !has_negative_stride(self) && !has_negative_stride(other) &&
                        !has_negative_stride(gamma) && add_rms_norm_api().valid();
    if (!native) {
        Tensor x_sum = self.add(other);
        const std::vector<int64_t> norm_shape = gamma.sizes().vec();
        Tensor y = Tensor::rms_norm(x_sum, norm_shape, gamma, epsilon);
        const std::vector<int64_t> rstd_shape =
            !shape.empty() && trailing_dims_match(shape, gamma)
                ? norm_stats_shape(shape, gamma.dim())
                : std::vector<int64_t>{1};
        Tensor rstd = empty_on(rstd_shape, DType::Float32, index_of(x_sum.device()));
        return {y, rstd, x_sum};
    }

    const DType dtype = self.dtype();
    const int index = index_of(self.device());
    const Tensor x1 = self.sizes().vec() == shape ? self : self.expand(shape).contiguous();
    const Tensor x2 = other.sizes().vec() == shape ? other : other.expand(shape).contiguous();
    const Tensor g = gamma.is_contiguous() ? gamma : contiguous_on_device(gamma);

    const std::vector<int64_t> rstd_shape = norm_stats_shape(shape, g.dim());
    Tensor y = empty_on(shape, dtype, index);
    // aclnnAddRmsNorm requires Float32 rstd with trailing normalized dims = 1,
    // and a non-null xOut tensor of the same shape and dtype as x1.
    Tensor rstd = empty_on(rstd_shape, DType::Float32, index);
    Tensor x_out = empty_on(shape, dtype, index);
    if (y.numel() == 0) return {y, rstd, x_out};

    AclArgs args;
    const AclTensorRef sr = args.tensor(x1);
    const AclTensorRef or_ = args.tensor(x2);
    const AclTensorRef gr = args.tensor(g);
    const AclTensorRef yr = args.tensor(y);
    const AclTensorRef rr = args.tensor(rstd);
    const AclTensorRef xr = args.tensor(x_out);
    add_rms_norm_api().run(index, sr, or_, gr, epsilon, yr, rr, xr);
    return {y, rstd, x_out};
}

namespace {

Tensor add_rms_norm_kernel(const Tensor& self, const Tensor& other, const Tensor& gamma,
                           double epsilon) {
    return std::get<0>(add_rms_norm_npu(self, other, gamma, epsilon));
}

// -- add_layer_norm ----------------------------------------------------------

const OpApi& add_layer_norm_api() {
    static const OpApi api("aclnnAddLayerNorm");
    return api;
}

} // namespace

// Native fused Add + LayerNorm: returns (y, mean, rstd, x_out).
std::tuple<Tensor, Tensor, Tensor, Tensor> add_layer_norm_npu(
    const Tensor& self, const Tensor& other, const Tensor& gamma, const Tensor& beta,
    double epsilon, bool additional_output) {
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    const bool native = self.device().is_privateuse1() && other.device().is_privateuse1() &&
                        gamma.device().is_privateuse1() && beta.device().is_privateuse1() &&
                        is_native_float(self.dtype()) && self.dtype() == other.dtype() &&
                        self.dtype() == gamma.dtype() && self.dtype() == beta.dtype() &&
                        gamma.sizes().vec() == beta.sizes().vec() &&
                        !shape.empty() && shape.size() <= static_cast<size_t>(kMaxAclDims) &&
                        trailing_dims_match(shape, gamma) &&
                        !has_negative_stride(self) && !has_negative_stride(other) &&
                        !has_negative_stride(gamma) && !has_negative_stride(beta) &&
                        add_layer_norm_api().valid();
    if (!native) {
        Tensor x_sum = self.add(other);
        const std::vector<int64_t> norm_shape = gamma.sizes().vec();
        auto res = Tensor::native_layer_norm(x_sum, norm_shape, gamma, beta, epsilon);
        return {std::get<0>(res), std::get<1>(res), std::get<2>(res), x_sum};
    }

    const DType dtype = self.dtype();
    const int index = index_of(self.device());
    const Tensor x1 = self.sizes().vec() == shape ? self : self.expand(shape).contiguous();
    const Tensor x2 = other.sizes().vec() == shape ? other : other.expand(shape).contiguous();
    const Tensor g = gamma.is_contiguous() ? gamma : contiguous_on_device(gamma);
    const Tensor b = beta.is_contiguous() ? beta : contiguous_on_device(beta);

    std::vector<int64_t> stats_shape;
    stats_shape.reserve(shape.size() - static_cast<size_t>(g.dim()) + 1);
    for (size_t i = 0; i < shape.size() - static_cast<size_t>(g.dim()); ++i) {
        stats_shape.push_back(shape[i]);
    }
    stats_shape.push_back(1);

    Tensor y = empty_on(shape, dtype, index);
    Tensor mean = empty_on(stats_shape, DType::Float32, index);
    Tensor rstd = empty_on(stats_shape, DType::Float32, index);
    Tensor x_out = empty_on(shape, dtype, index);
    if (y.numel() == 0) return {y, mean, rstd, x_out};

    AclArgs args;
    const AclTensorRef sr = args.tensor(x1);
    const AclTensorRef or_ = args.tensor(x2);
    const AclTensorRef gr = args.tensor(g);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef yr = args.tensor(y);
    const AclTensorRef mr = args.tensor(mean);
    const AclTensorRef rr = args.tensor(rstd);
    const AclTensorRef xr = args.tensor(x_out);
    add_layer_norm_api().run(index, sr, or_, gr, br, AclTensorRef(), epsilon, additional_output,
                             yr, mr, rr, xr);
    return {y, mean, rstd, x_out};
}

namespace {

Tensor add_layer_norm_kernel(const Tensor& self, const Tensor& other, const Tensor& gamma,
                             const Tensor& beta, double epsilon) {
    return std::get<0>(add_layer_norm_npu(self, other, gamma, beta, epsilon, false));
}

// -- scaled dot product attention --------------------------------------------

bool sdpa_native(const Tensor& query, const Tensor& key, const Tensor& value,
                 const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
                 bool enable_gqa) {
    auto on = [](const Tensor& t) {
        return t.device().is_privateuse1() && is_native_float(t.dtype()) &&
               t.dim() == 4 && !has_negative_stride(t) && t.numel() > 0;
    };
    if (!on(query) || !on(key) || !on(value)) return false;
    if (query.dtype() != key.dtype() || query.dtype() != value.dtype()) return false;
    if (dropout_p != 0.0) return false;
    const std::vector<int64_t> q = query.sizes().vec();
    const std::vector<int64_t> k = key.sizes().vec();
    const std::vector<int64_t> v = value.sizes().vec();
    if (k != v || q[0] != k[0] || q[3] != k[3] || q[3] == 0) return false;
    if (enable_gqa ? (k[1] <= 0 || q[1] % k[1] != 0) : (q[1] != k[1])) return false;
    if (attn_mask.has_value() && !attn_mask->defined()) return false;
    if (is_causal && attn_mask.has_value()) return false;
    if (attn_mask.has_value()) {
        const Tensor& mask = *attn_mask;
        if (!mask.device().is_privateuse1() || mask.dim() > kMaxAclDims ||
            has_negative_stride(mask)) {
            return false;
        }
        if (mask.dtype() != DType::Bool) {
            aclDataType probe = ACL_DT_UNDEFINED;
            if (!acl_dtype_of(mask.dtype(), &probe)) return false;
        }
    }
    return true;
}

Tensor sdpa_safe_softmax(const Tensor& scores) {
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const Tensor row_max = Tensor::amax(scores, {-1}, true);
    const Tensor pivot = Tensor::where(row_max.eq(Scalar(neg_inf)), Scalar(0.0), row_max);
    const Tensor shifted = scores.sub(pivot).exp();
    const Tensor total = shifted.sum({-1}, true, DType::Undefined);
    return Tensor::where(total.eq(Scalar(0.0)), Scalar(0.0), shifted.div(total));
}

const OpApi& flash_attention_api() {
    static const OpApi api("aclnnPromptFlashAttentionV3");
    return api;
}

const OpApi& flash_infer_v5_api() {
    static const OpApi api("aclnnFusedInferAttentionScoreV5");
    return api;
}

const OpApi& flash_score_api() {
    static const OpApi api("aclnnFlashAttentionScore");
    return api;
}

// Detect whether a 4D [B, N, S, D] tensor is actually contiguous in BSND memory
// order (i.e. created by view(B, S, N, D).transpose(1, 2)), so we can run
// FlashAttention directly in BSND layout with ZERO copy!
bool is_transposed_bsnd(const Tensor& t) {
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

// Bounded FIFO ring cache of recent training-mode FlashAttention forward
// outputs + softmax stats so scaled_dot_product_attention_backward executes
// aclnnFlashAttentionScoreGrad in a SINGLE kernel without recomputing forward.
constexpr size_t kMaxSavedFlash = 64;

std::mutex& flash_cache_mutex() {
    static std::mutex* mu = new std::mutex();
    return *mu;
}

std::deque<FlashSavedEntry>& flash_cache_entries() {
    static std::deque<FlashSavedEntry>* entries = new std::deque<FlashSavedEntry>();
    return *entries;
}

} // namespace

// Compressed [2048, 2048] upper-triangular Bool causal mask (True = masked)
// required by Ascend FlashAttention sparse_mode = 2 (leftUpCausal).
const Tensor& causal_flag_mask(int index) {
    static std::mutex lock;
    static std::vector<Tensor>* masks = new std::vector<Tensor>();
    std::lock_guard<std::mutex> guard(lock);
    if (static_cast<int>(masks->size()) <= index) masks->resize(index + 1);
    Tensor& mask = (*masks)[index];
    if (!mask.defined()) {
        Tensor ones = empty_on({2048, 2048}, DType::Float32, index);
        ones.fill_(Scalar(1.0));
        mask = cast_on_device(ones.sub(ones.tril(0)), DType::Bool);
    }
    return mask;
}

// Complement a TensorPlay Bool mask (True = keep) into Ascend's
// FlashAttention convention (True = mask out) in a 4D broadcastable shape.
std::optional<Tensor> flash_flag_mask(const Tensor& mask, int64_t batch, int64_t heads,
                                      int64_t rows, int64_t cols) {
    if (mask.dtype() != DType::Bool || has_negative_stride(mask)) {
        return std::nullopt;
    }
    const Tensor m = mask.is_contiguous() ? mask : contiguous_on_device(mask);
    const std::vector<int64_t> sizes = m.sizes().vec();
    std::vector<int64_t> shape;
    if (sizes.size() == 2 && sizes[0] == rows && sizes[1] == cols) {
        shape = {1, 1, rows, cols};
    } else if (sizes.size() == 3 && sizes[1] == rows && sizes[2] == cols &&
               (sizes[0] == batch || sizes[0] == 1)) {
        shape = {sizes[0], 1, rows, cols};
    } else if (sizes.size() == 4 && sizes[2] == rows && sizes[3] == cols &&
               (sizes[1] == 1 || sizes[1] == heads) &&
               (sizes[0] == batch || sizes[0] == 1)) {
        shape = sizes;
    } else {
        return std::nullopt;
    }
    return m.reshape(shape).logical_not();
}

void sdpa_flash_cache_save(FlashSavedEntry entry) {
    std::lock_guard<std::mutex> guard(flash_cache_mutex());
    auto& q = flash_cache_entries();
    if (q.size() >= kMaxSavedFlash) q.pop_front();
    q.push_back(std::move(entry));
}

inline std::optional<uint32_t> try_flash_version(const Tensor& t) {
    try {
        return t._version();
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<FlashSavedEntry> sdpa_flash_cache_pop(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, bool is_causal, double scale) {
    const auto qv_opt = try_flash_version(query);
    const auto kv_opt = try_flash_version(key);
    const auto vv_opt = try_flash_version(value);
    if (!qv_opt || !kv_opt || !vv_opt) return std::nullopt;
    const void* qi = query.unsafeGetTensorImpl().get();
    const void* ki = key.unsafeGetTensorImpl().get();
    const void* vi = value.unsafeGetTensorImpl().get();
    const void* qp = bytes_of(query);
    const void* kp = bytes_of(key);
    const void* vp = bytes_of(value);
    const uint32_t qv = *qv_opt;
    const uint32_t kv = *kv_opt;
    const uint32_t vv = *vv_opt;
    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    const void* mp = has_mask ? bytes_of(*attn_mask) : nullptr;

    std::lock_guard<std::mutex> guard(flash_cache_mutex());
    auto& q = flash_cache_entries();
    // Search newest-first (reverse order matches backprop layer order).
    for (auto it = q.rbegin(); it != q.rend(); ++it) {
        if (it->q_impl == qi && it->k_impl == ki && it->v_impl == vi &&
            it->q_ptr == qp && it->k_ptr == kp && it->v_ptr == vp &&
            it->q_ver == qv && it->k_ver == kv && it->v_ver == vv &&
            it->is_causal == is_causal && it->has_mask == has_mask &&
            it->mask_ptr == mp && std::abs(it->scale - scale) <= 1e-12) {
            FlashSavedEntry hit = std::move(*it);
            q.erase(std::next(it).base());
            return hit;
        }
    }
    return std::nullopt;
}

// Execute aclnnFlashAttentionScore forward and return (out, softmax_max, softmax_sum).
// Supports BNSD and zero-copy BSND, GQA (heads % kv_heads == 0), causal,
// boolean masks, and FP16/BF16/FP32.
std::optional<FlashForwardResult> sdpa_flash_forward(
    const Tensor& query, const Tensor& key, const Tensor& value,
    const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa, std::optional<double> softcap) {
    if (!flash_score_api().valid()) return std::nullopt;
    auto on = [](const Tensor& t) {
        return t.device().is_privateuse1() && t.dim() == 4 &&
               !has_negative_stride(t) && t.numel() > 0;
    };
    if (!on(query) || !on(key) || !on(value)) return std::nullopt;

    const DType dtype = query.dtype();
    if (dtype != DType::Float16 && dtype != DType::BFloat16 && dtype != DType::Float32) {
        return std::nullopt;
    }
    if (key.dtype() != dtype || value.dtype() != dtype) return std::nullopt;
    if (dropout_p != 0.0) return std::nullopt;
    if (softcap.has_value() && *softcap > 0.0) return std::nullopt;
    if (key.sizes().vec() != value.sizes().vec()) return std::nullopt;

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

    // Use zero-copy BSND layout when all three inputs are transposed-BSND views!
    const bool use_bsnd =
        is_transposed_bsnd(query) && is_transposed_bsnd(key) && is_transposed_bsnd(value);
    Tensor q_in, k_in, v_in, out_buf;
    static char layout_bnsd[] = "BNSD";
    static char layout_bsnd[] = "BSND";
    char* layout = use_bsnd ? layout_bsnd : layout_bnsd;
    if (use_bsnd) {
        q_in = query.transpose(1, 2);
        k_in = key.transpose(1, 2);
        v_in = value.transpose(1, 2);
        out_buf = empty_on({batch, rows, heads, head_dim}, dtype, index);
    } else {
        q_in = query.is_contiguous() ? query : contiguous_on_device(query);
        k_in = key.is_contiguous() ? key : contiguous_on_device(key);
        v_in = value.is_contiguous() ? value : contiguous_on_device(value);
        out_buf = empty_on({batch, heads, rows, head_dim}, dtype, index);
    }

    Tensor softmax_max = empty_on({batch, heads, rows, 8}, DType::Float32, index);
    Tensor softmax_sum = empty_on({batch, heads, rows, 8}, DType::Float32, index);
    // inner_precise: 0 for high-perf FP16/BF16, 2 for masked multi-row exactness
    // or FP32 precision.
    const int64_t inner_precise =
        (dtype == DType::Float32 || (!is_causal && rows > 1 && has_mask)) ? 2 : 0;

    AclArgs args;
    flash_score_api().run(
        index,
        args.tensor(q_in),
        args.tensor(k_in),
        args.tensor(v_in),
        AclTensorRef(),                                      // realShiftOptional
        AclTensorRef(),                                      // dropMaskOptional
        AclTensorRef(),                                      // paddingMaskOptional
        flag.defined() ? args.tensor(flag) : AclTensorRef(), // attenMaskOptional
        AclIntArrayRef(),                                    // prefixOptional
        weight,
        1.0,                                                 // keepProb
        pre_tokens,
        next_tokens,
        heads,                                               // headNum (Q heads)
        layout,
        inner_precise,
        sparse_mode,
        args.tensor(softmax_max),
        args.tensor(softmax_sum),
        AclTensorRef(),                                      // softmaxOutOut
        args.tensor(out_buf));

    Tensor out = use_bsnd ? out_buf.transpose(1, 2) : out_buf;
    return FlashForwardResult{std::move(out), std::move(softmax_max), std::move(softmax_sum)};
}

namespace {

std::optional<Tensor> sdpa_flash(const Tensor& query, const Tensor& key, const Tensor& value,
                                 const std::optional<Tensor>& attn_mask, double dropout_p,
                                 bool is_causal, std::optional<double> scale, bool enable_gqa,
                                 std::optional<double> softcap) {
    auto on = [](const Tensor& t) {
        return t.device().is_privateuse1() && t.dim() == 4 &&
               !has_negative_stride(t) && t.numel() > 0;
    };
    if (!on(query) || !on(key) || !on(value)) return std::nullopt;

    const DType dtype = query.dtype();
    const bool single = dtype == DType::Float32;
    if (!single && dtype != DType::Float16 && dtype != DType::BFloat16) return std::nullopt;
    if (key.dtype() != dtype || value.dtype() != dtype) return std::nullopt;
    if (dropout_p != 0.0) return std::nullopt;
    if (softcap.has_value() && *softcap > 0.0) return std::nullopt;
    if (key.sizes().vec() != value.sizes().vec()) return std::nullopt;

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
    const bool needs_grad =
        query.requires_grad() || key.requires_grad() || value.requires_grad();

    // Runtime selector:
    //  - Training (needs_grad): always use aclnnFlashAttentionScore and save
    //    (out, softmax_max, softmax_sum) for single-kernel backward!
    //  - Inference decode (rows == 1) or TP_NPU_SDPA=fia: use CANN 9.2
    //    aclnnFusedInferAttentionScoreV5 (supports GQA, causal, decode/prefill).
    //  - TP_NPU_SDPA=pfa: aclnnPromptFlashAttentionV3.
    //  - Default prefill inference: aclnnFlashAttentionScore (supports GQA,
    //    causal, bool masks, FP16/BF16/FP32, and zero-copy BSND!).
    static const int sdpa_mode = [] {
        const char* env = std::getenv("TP_NPU_SDPA");
        if (env != nullptr) {
            if (env[0] == 'f' && env[1] == 'i') return 1; // FIA V5
            if (env[0] == 'p' && env[1] == 'f') return 2; // PFA V3
        }
        return 0; // auto
    }();

    // Decode inference fast path via CANN 9.2 aclnnFusedInferAttentionScoreV5.
    if (!needs_grad && !single && flash_infer_v5_api().valid() &&
        (sdpa_mode == 1 || (sdpa_mode == 0 && rows == 1 && !has_mask))) {
        int64_t sparse_mode = 0;
        int64_t pre_tokens = 2147483647;
        int64_t next_tokens = 2147483647;
        Tensor flag;
        if (is_causal) {
            // Decode with rows == 1 and causal: position 0 attends to col 0.
            // Use sparse_mode = 2 with compressed causal mask when rows > 1;
            // for rows == 1, leftUpCausal (j <= 0) only keeps col 0, so in
            // decode S_q=1, S_kv>1, is_causal=True keeps only col 0.
            sparse_mode = 2;
            next_tokens = 0;
            flag = causal_flag_mask(index);
        } else if (has_mask) {
            auto complemented = flash_flag_mask(*attn_mask, batch, heads, rows, cols);
            if (!complemented) return std::nullopt;
            sparse_mode = 1;
            flag = *complemented;
        }
        const bool use_bsnd =
            is_transposed_bsnd(query) && is_transposed_bsnd(key) && is_transposed_bsnd(value);
        static char layout_bnsd[] = "BNSD";
        static char layout_bsnd[] = "BSND";
        char* layout = use_bsnd ? layout_bsnd : layout_bnsd;
        Tensor q_in = use_bsnd ? query.transpose(1, 2)
                               : (query.is_contiguous() ? query : contiguous_on_device(query));
        Tensor k_in = use_bsnd ? key.transpose(1, 2)
                               : (key.is_contiguous() ? key : contiguous_on_device(key));
        Tensor v_in = use_bsnd ? value.transpose(1, 2)
                               : (value.is_contiguous() ? value : contiguous_on_device(value));
        Tensor out_buf = use_bsnd ? empty_on({batch, rows, heads, head_dim}, dtype, index)
                                  : empty_on({batch, heads, rows, head_dim}, dtype, index);
        const std::vector<Tensor> k_list = {k_in};
        const std::vector<Tensor> v_list = {v_in};
        const int64_t inner_precise = (!is_causal && rows > 1 && has_mask) ? 2 : 0;
        AclArgs args;
        flash_infer_v5_api().run(
            index,
            args.tensor(q_in),
            args.tensor_list(k_list),
            args.tensor_list(v_list),
            AclTensorRef(),                                      // pseShiftOptional
            flag.defined() ? args.tensor(flag) : AclTensorRef(), // attenMaskOptional
            AclIntArrayRef(),                                    // actualSeqLengthsOptional
            AclIntArrayRef(),                                    // actualSeqLengthsKvOptional
            AclTensorRef(), AclTensorRef(), AclTensorRef(),      // deqScale1, quantScale1, deqScale2
            AclTensorRef(), AclTensorRef(),                      // quantScale2, quantOffset2
            AclTensorRef(), AclTensorRef(),                      // antiquantScale, antiquantOffset
            AclTensorRef(),                                      // blockTableOptional
            AclTensorRef(), AclTensorRef(),                      // queryPaddingSize, kvPaddingSize
            AclTensorRef(), AclTensorRef(),                      // keyAntiquantScale/Offset
            AclTensorRef(), AclTensorRef(),                      // valueAntiquantScale/Offset
            AclTensorRef(), AclTensorRef(),                      // keySharedPrefix, valueSharedPrefix
            AclIntArrayRef(),                                    // actualSharedPrefixLenOptional
            AclTensorRef(), AclTensorRef(), AclTensorRef(),      // queryRope, keyRope, keyRopeAntiquantScale
            AclTensorRef(), AclTensorRef(),                      // dequantScaleQuery, learnableSink
            AclIntArrayRef(), AclIntArrayRef(),                  // qStartIdx, kvStartIdx
            heads,
            weight,
            pre_tokens,
            next_tokens,
            layout,
            kv_heads,
            sparse_mode,
            inner_precise,
            static_cast<int64_t>(0),                             // blockSize
            static_cast<int64_t>(0),                             // antiquantMode
            false,                                               // softmaxLseFlag
            static_cast<int64_t>(0),                             // keyAntiquantMode
            static_cast<int64_t>(0),                             // valueAntiquantMode
            static_cast<int64_t>(0),                             // queryQuantMode
            static_cast<int64_t>(0),                             // pseType
            args.tensor(out_buf),
            AclTensorRef());                                     // softmaxLse
        return use_bsnd ? out_buf.transpose(1, 2) : out_buf;
    }

    // Explicit PFA V3 override for inference benchmarking.
    if (!needs_grad && !single && sdpa_mode == 2 && flash_attention_api().valid()) {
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
        Tensor q_in = query.is_contiguous() ? query : contiguous_on_device(query);
        Tensor k_in = key.is_contiguous() ? key : contiguous_on_device(key);
        Tensor v_in = value.is_contiguous() ? value : contiguous_on_device(value);
        Tensor out = empty_on({batch, heads, rows, head_dim}, dtype, index);
        static char layout[] = "BNSD";
        const int64_t inner_precise = (!is_causal && rows > 1 && has_mask) ? 2 : 0;
        AclArgs args;
        flash_attention_api().run(
            index, args.tensor(q_in), args.tensor(k_in), args.tensor(v_in),
            AclTensorRef(),
            flag.defined() ? args.tensor(flag) : AclTensorRef(),
            AclIntArrayRef(), AclIntArrayRef(),
            AclTensorRef(), AclTensorRef(), AclTensorRef(), AclTensorRef(), AclTensorRef(),
            heads, weight, pre_tokens, next_tokens, layout, kv_heads,
            sparse_mode, inner_precise, args.tensor(out));
        return out;
    }

    // Primary path: aclnnFlashAttentionScore (supports GQA, causal, bool mask,
    // FP16/BF16/FP32, BNSD & zero-copy BSND, and produces exact stats for
    // single-kernel backward!).
    auto res = sdpa_flash_forward(query, key, value, attn_mask, dropout_p, is_causal, scale,
                                  enable_gqa, softcap);
    if (!res) return std::nullopt;

    if (needs_grad) {
        const bool use_bsnd =
            is_transposed_bsnd(query) && is_transposed_bsnd(key) && is_transposed_bsnd(value);
        FlashSavedEntry entry;
        entry.q_impl = query.unsafeGetTensorImpl().get();
        entry.k_impl = key.unsafeGetTensorImpl().get();
        entry.v_impl = value.unsafeGetTensorImpl().get();
        entry.q_ptr = bytes_of(query);
        entry.k_ptr = bytes_of(key);
        entry.v_ptr = bytes_of(value);
        const auto qv_opt = try_flash_version(query);
        const auto kv_opt = try_flash_version(key);
        const auto vv_opt = try_flash_version(value);
        if (qv_opt && kv_opt && vv_opt) {
            entry.q_ver = *qv_opt;
            entry.k_ver = *kv_opt;
            entry.v_ver = *vv_opt;
            entry.is_causal = is_causal;
            entry.has_mask = has_mask;
            entry.mask_ptr = has_mask ? bytes_of(*attn_mask) : nullptr;
            entry.scale = weight;
            entry.sparse_mode = is_causal ? 2 : (has_mask ? 1 : 0);
            entry.next_tokens = is_causal ? 0 : 2147483647;
            entry.bsnd_layout = use_bsnd;
            entry.out = res->out;
            entry.softmax_max = res->softmax_max;
            entry.softmax_sum = res->softmax_sum;
            sdpa_flash_cache_save(std::move(entry));
        }
    }
    return res->out;
}

Tensor sdpa_kernel(const Tensor& query, const Tensor& key, const Tensor& value,
                   const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
                   std::optional<double> scale, bool enable_gqa, std::optional<double> softcap) {
    if (auto fused = sdpa_flash(query, key, value, attn_mask, dropout_p, is_causal, scale,
                                enable_gqa, softcap)) {
        return *fused;
    }
    if (!sdpa_native(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)) {
        return cpu_fallback::Kernel<"scaled_dot_product_attention",
                                    sig::scaled_dot_product_attention>::call(
            query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa, softcap);
    }
    const DType origin = query.dtype();
    const bool reduce = origin == DType::Float16 || origin == DType::BFloat16;
    const DType compute = reduce ? DType::Float32 : origin;
    const Tensor q = reduce ? cast_on_device(query, compute) : query;
    const Tensor key_compute = reduce ? cast_on_device(key, compute) : key;
    const Tensor value_compute = reduce ? cast_on_device(value, compute) : value;
    const int64_t heads = q.sizes()[1];
    auto repeat_heads = [&](const Tensor& t) {
        if (!enable_gqa || t.sizes()[1] == heads) return t;
        const int64_t groups = t.sizes()[1];
        const int64_t repeat = heads / groups;
        const int64_t batch = t.sizes()[0];
        const int64_t length = t.sizes()[2];
        const int64_t width = t.sizes()[3];
        return t.unsqueeze(-3)
            .expand({batch, groups, repeat, length, width})
            .reshape({batch, heads, length, width});
    };
    const Tensor k = repeat_heads(key_compute);
    const Tensor v = repeat_heads(value_compute);
    const int64_t head_dim = query.sizes()[3];
    const double weight =
        scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(head_dim));
    const double root = std::sqrt(std::abs(weight));
    Tensor attn = q.mul(Scalar(weight < 0.0 ? -root : root))
                      .matmul(k.transpose(-2, -1).mul(Scalar(root)));
    if (softcap.has_value() && *softcap > 0.0) {
        const double cap = *softcap;
        attn = attn.div(Scalar(cap)).tanh().mul(Scalar(cap));
    }
    const double neg_inf = -std::numeric_limits<double>::infinity();
    if (is_causal) {
        const int64_t rows = query.sizes()[2];
        const int64_t cols = key.sizes()[2];
        Tensor lower = empty_on({rows, cols}, compute, index_of(query.device()));
        lower.fill_(Scalar(1.0));
        attn = attn.add(lower.tril(0).log());
    }
    const bool has_mask = attn_mask.has_value();
    if (has_mask) {
        const Tensor& mask = *attn_mask;
        if (mask.dtype() == DType::Bool) {
            attn = Tensor::where(mask, attn, Scalar(neg_inf));
        } else {
            attn = attn.add(mask.dtype() == compute ? mask : cast_on_device(mask, compute));
        }
    }
    Tensor probs = is_causal || has_mask ? sdpa_safe_softmax(attn)
                                         : Tensor::_softmax(attn, -1, false);
    const Tensor out = probs.matmul(v);
    return reduce ? cast_on_device(out, origin) : out;
}

// -- SwiGLU / SiLU gating (native CANN 9.2 aclnnSwiGlu / aclnnSwiGluGrad) ----

const OpApi& swiglu_api() {
    static const OpApi api("aclnnSwiGlu");
    return api;
}

const OpApi& swiglu_grad_api() {
    static const OpApi api("aclnnSwiGluGrad");
    return api;
}

// Single-kernel SwiGLU on a packed tensor whose last axis is [gate, up].
// aclnnSwiGlu splits along ``dim`` into (a, b) and computes silu(a) * b.
Tensor silu_and_mul_kernel(const Tensor& input) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"silu_and_mul", sig::silu_and_mul>::call(input);
    };
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dim() == 0 || input.dim() > kMaxAclDims || has_negative_stride(input)) {
        return host();
    }
    const int64_t axis = input.dim() - 1;
    const int64_t width = input.size(axis);
    if ((width & 1) != 0) return host();
    const int64_t half = width / 2;
    std::vector<int64_t> out_shape = input.sizes().vec();
    out_shape[static_cast<size_t>(axis)] = half;
    const int index = index_of(input.device());
    if (input.numel() == 0) return empty_on(out_shape, input.dtype(), index);

    if (swiglu_api().valid()) {
        const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
        Tensor out = empty_on(out_shape, input.dtype(), index);
        AclArgs args;
        swiglu_api().run(index, args.tensor(x), axis, args.tensor(out));
        return out;
    }

    const Tensor gate = input.narrow(axis, 0, half);
    const Tensor up = input.narrow(axis, half, half);
    const Tensor out = gate.silu().mul(up);
    return out.device().is_privateuse1() ? out : host();
}

// Single-kernel SwiGLU backward on a packed [gate, up] tensor.
Tensor silu_and_mul_backward_kernel(const Tensor& grad, const Tensor& input) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"silu_and_mul_backward",
                                    sig::silu_and_mul_backward>::call(grad, input);
    };
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dim() == 0 || input.dim() > kMaxAclDims || grad.device() != input.device() ||
        grad.dtype() != input.dtype() || has_negative_stride(grad) ||
        has_negative_stride(input)) {
        return host();
    }
    const int64_t axis = input.dim() - 1;
    const int64_t width = input.size(axis);
    const int64_t half = width / 2;
    if (width != 2 * half || grad.dim() != input.dim()) return host();
    std::vector<int64_t> expect = input.sizes().vec();
    expect[static_cast<size_t>(axis)] = half;
    if (grad.sizes().vec() != expect) return host();

    const int index = index_of(input.device());
    if (input.numel() == 0) return empty_on(input.sizes().vec(), input.dtype(), index);

    if (swiglu_grad_api().valid()) {
        const Tensor dy = grad.is_contiguous() ? grad : contiguous_on_device(grad);
        const Tensor x = input.is_contiguous() ? input : contiguous_on_device(input);
        Tensor dx = empty_on(x.sizes().vec(), x.dtype(), index);
        AclArgs args;
        swiglu_grad_api().run(index, args.tensor(dy), args.tensor(x), axis, args.tensor(dx));
        return dx;
    }

    const Tensor gate = input.narrow(axis, 0, half);
    const Tensor up = input.narrow(axis, half, half);
    const Tensor s = gate.sigmoid();
    const Tensor inner = gate.mul(s.neg().add(Scalar(1))).add(Scalar(1));
    const Tensor gate_grad = grad.mul(up).mul(s).mul(inner);
    const Tensor up_grad = grad.mul(gate).mul(s);
    const Tensor out = Tensor::cat({gate_grad, up_grad}, axis);
    return out.device().is_privateuse1() ? out : host();
}

// Separate-tensor silu(gate) * up forward: 2 native aclnn ops directly without
// doubling memory bandwidth through a cat copy.
Tensor silu_mul_kernel(const Tensor& gate, const Tensor& up) {
    auto host = [&]() { return cpu_fallback::Kernel<"silu_mul", sig::silu_mul>::call(gate, up); };
    if (!gate.device().is_privateuse1() || !up.device().is_privateuse1() ||
        gate.dtype() != up.dtype() || !is_native_float(gate.dtype()) ||
        gate.sizes().vec() != up.sizes().vec() || gate.numel() == 0) {
        return host();
    }
    const Tensor out = gate.silu().mul(up);
    return out.device().is_privateuse1() ? out : host();
}

Tensor fused_swiglu_kernel(const Tensor& gate, const Tensor& up) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"fused_swiglu", sig::fused_swiglu>::call(gate, up);
    };
    if (!gate.device().is_privateuse1() || !up.device().is_privateuse1() ||
        gate.dtype() != up.dtype() || !is_native_float(gate.dtype()) ||
        gate.sizes().vec() != up.sizes().vec() || gate.numel() == 0) {
        return host();
    }
    const Tensor out = gate.silu().mul(up);
    return out.device().is_privateuse1() ? out : host();
}

// Separate-tensor SwiGLU backward: fuses 9 elementwise ops into 1 cat + 1
// aclnnSwiGluGrad kernel (with zero-copy narrow views for gate_grad / up_grad).
std::optional<std::tuple<Tensor, Tensor>> silu_mul_grad(const Tensor& grad, const Tensor& gate,
                                                        const Tensor& up) {
    if (!grad.device().is_privateuse1() || !gate.device().is_privateuse1() ||
        !up.device().is_privateuse1() || grad.dtype() != gate.dtype() ||
        gate.dtype() != up.dtype() || !is_native_float(gate.dtype()) ||
        grad.sizes().vec() != gate.sizes().vec() ||
        gate.sizes().vec() != up.sizes().vec() || gate.numel() == 0 ||
        has_negative_stride(grad) || has_negative_stride(gate) || has_negative_stride(up)) {
        return std::nullopt;
    }
    if (swiglu_grad_api().valid() && gate.dim() >= 1 && gate.dim() <= kMaxAclDims) {
        const int index = index_of(gate.device());
        const int64_t axis = gate.dim() - 1;
        const int64_t half = gate.size(axis);
        const Tensor packed = Tensor::cat({gate, up}, axis);
        const Tensor dy = grad.is_contiguous() ? grad : contiguous_on_device(grad);
        Tensor dx = empty_on(packed.sizes().vec(), packed.dtype(), index);
        AclArgs args;
        swiglu_grad_api().run(index, args.tensor(dy), args.tensor(packed), axis, args.tensor(dx));
        return std::make_tuple(dx.narrow(axis, 0, half), dx.narrow(axis, half, half));
    }
    const Tensor s = gate.sigmoid();
    const Tensor inner = gate.mul(s.neg().add(Scalar(1))).add(Scalar(1));
    const Tensor gate_grad = grad.mul(up).mul(s).mul(inner);
    const Tensor up_grad = grad.mul(gate).mul(s);
    if (!gate_grad.device().is_privateuse1() || !up_grad.device().is_privateuse1()) {
        return std::nullopt;
    }
    return std::make_tuple(gate_grad, up_grad);
}

std::tuple<Tensor, Tensor> silu_mul_backward_kernel(const Tensor& grad, const Tensor& gate,
                                                    const Tensor& up) {
    if (auto r = silu_mul_grad(grad, gate, up)) return *r;
    return cpu_fallback::Kernel<"silu_mul_backward", sig::silu_mul_backward>::call(
        grad, gate, up);
}

std::tuple<Tensor, Tensor> fused_swiglu_backward_kernel(const Tensor& grad, const Tensor& gate,
                                                        const Tensor& up) {
    if (auto r = silu_mul_grad(grad, gate, up)) return *r;
    return cpu_fallback::Kernel<"fused_swiglu_backward", sig::fused_swiglu_backward>::call(
        grad, gate, up);
}

// -- Continuous-field physics attention, kNN search & fused cross entropy ----

std::tuple<Tensor, Tensor> physics_slice_aggregate_npu(
    const Tensor& features, const Tensor& slice_logits,
    const std::optional<Tensor>& point_mask, double inv_temp) {
    TP_CHECK(features.dim() == 4 && slice_logits.dim() == 4,
             "_physics_slice_aggregate: expected 4-D features [B,H,N,D] and slice_logits [B,H,N,M]");
    const int64_t B = features.size(0);
    const int64_t H = features.size(1);
    const int64_t N = features.size(2);
    const int64_t D = features.size(3);
    const int64_t M = slice_logits.size(3);
    TP_CHECK(slice_logits.size(0) == B && slice_logits.size(1) == H && slice_logits.size(2) == N,
             "_physics_slice_aggregate: leading dimensions [B,H,N] must match");
    const bool has_mask = point_mask.has_value() && point_mask->defined();
    if (has_mask) {
        TP_CHECK(point_mask->dim() == 2 && point_mask->size(0) == B && point_mask->size(1) == N,
                 "_physics_slice_aggregate: point_mask must have shape [B, N]");
    }
    const DType out_dt = (features.dtype() == DType::Float64) ? DType::Float64 : DType::Float32;
    const Tensor f = features.dtype() == out_dt ? features : cast_on_device(features, out_dt);
    const Tensor l =
        slice_logits.dtype() == out_dt ? slice_logits : cast_on_device(slice_logits, out_dt);
    Tensor scaled = inv_temp == 1.0 ? l : l.mul(Scalar(inv_temp));
    Tensor w = scaled.softmax(-1);
    if (has_mask) {
        Tensor pm = point_mask->dtype() == out_dt ? *point_mask
                                                  : cast_on_device(*point_mask, out_dt);
        w = w.mul(pm.reshape({B, 1, N, 1}));
    }
    Tensor den = w.sum(2, false).unsqueeze(-1);
    Tensor wt = w.reshape({B * H, N, M}).transpose(1, 2).contiguous();
    Tensor ff = f.reshape({B * H, N, D}).contiguous();
    Tensor num = wt.bmm(ff).view({B, H, M, D});
    return {num, den};
}

std::tuple<Tensor, Tensor> physics_slice_aggregate_backward_npu(
    const Tensor& grad_num, const Tensor& grad_den, const Tensor& features,
    const Tensor& slice_logits, const std::optional<Tensor>& point_mask, double inv_temp) {
    const int64_t B = features.size(0);
    const int64_t H = features.size(1);
    const int64_t N = features.size(2);
    const int64_t D = features.size(3);
    const int64_t M = slice_logits.size(3);
    const bool has_mask = point_mask.has_value() && point_mask->defined();
    const DType dt = (features.dtype() == DType::Float64 || slice_logits.dtype() == DType::Float64)
                         ? DType::Float64
                         : DType::Float32;
    const Tensor gn = grad_num.dtype() == dt ? grad_num : cast_on_device(grad_num, dt);
    const Tensor gd = grad_den.dtype() == dt ? grad_den : cast_on_device(grad_den, dt);
    const Tensor f = features.dtype() == dt ? features : cast_on_device(features, dt);
    const Tensor l = slice_logits.dtype() == dt ? slice_logits : cast_on_device(slice_logits, dt);

    Tensor scaled = inv_temp == 1.0 ? l : l.mul(Scalar(inv_temp));
    Tensor probs = scaled.softmax(-1);
    Tensor w = probs;
    std::optional<Tensor> pm_4d;
    if (has_mask) {
        Tensor pm = point_mask->dtype() == dt ? *point_mask : cast_on_device(*point_mask, dt);
        pm_4d = pm.reshape({B, 1, N, 1});
        w = probs.mul(*pm_4d);
    }

    Tensor w_3d = w.reshape({B * H, N, M}).contiguous();
    Tensor gn_3d = gn.reshape({B * H, M, D}).contiguous();
    Tensor f_3d = f.reshape({B * H, N, D}).contiguous();
    Tensor g_feat = w_3d.bmm(gn_3d).view({B, H, N, D});
    Tensor dot = f_3d.bmm(gn_3d.transpose(1, 2).contiguous()).view({B, H, N, M});
    Tensor gp = dot.add(gd.reshape({B, H, 1, M}));
    if (pm_4d.has_value()) {
        gp = gp.mul(*pm_4d);
    }
    Tensor dot_gp = probs.mul(gp).sum(-1, true);
    Tensor g_logits = probs.mul(gp.sub(dot_gp)).mul(Scalar(inv_temp));

    if (g_feat.dtype() != features.dtype()) {
        g_feat = cast_on_device(g_feat, features.dtype());
    }
    if (g_logits.dtype() != slice_logits.dtype()) {
        g_logits = cast_on_device(g_logits, slice_logits.dtype());
    }
    return {g_feat, g_logits};
}

std::tuple<Tensor, Tensor> knn_search_npu(const Tensor& query, const Tensor& support, int64_t k,
                                          bool return_squared) {
    TP_CHECK(query.dim() == 3 && support.dim() == 3,
             "_knn_search: expected 3-D query [B,N,D] and support [B,M,D]");
    const int64_t B = query.size(0);
    const int64_t N = query.size(1);
    const int64_t D = query.size(2);
    const int64_t M = support.size(1);
    TP_CHECK(support.size(0) == B && support.size(2) == D,
             "_knn_search: batch and coordinate dimensions must match");
    TP_CHECK(k >= 1 && k <= M, "_knn_search: k must be in [1, M]");

    const DType dt = (query.dtype() == DType::Float64) ? DType::Float64 : DType::Float32;
    const Tensor q = query.dtype() == dt ? query : cast_on_device(query, dt);
    const Tensor s = support.dtype() == dt ? support : cast_on_device(support, dt);

    Tensor dist2;
    if (B * N * M * D <= 262144) {
        Tensor diff = q.unsqueeze(2).sub(s.unsqueeze(1));
        dist2 = diff.mul(diff).sum(-1, false);
    } else {
        Tensor q2 = q.mul(q).sum(-1, true);
        Tensor s2 = s.mul(s).sum(-1, false).unsqueeze(1);
        Tensor qc = q.is_contiguous() ? q : contiguous_on_device(q);
        Tensor st = s.transpose(1, 2).contiguous();
        dist2 = q2.add(s2).sub(qc.bmm(st).mul(Scalar(2.0))).clamp(Scalar(0.0), std::nullopt);
    }

    auto [vals, indices] = Tensor::topk(dist2, k, -1, /*largest=*/false, /*sorted=*/true);
    if (!return_squared) {
        vals = vals.clamp(Scalar(0.0), std::nullopt).sqrt();
    }
    if (vals.dtype() != query.dtype()) {
        vals = cast_on_device(vals, query.dtype());
    }
    if (indices.dtype() != DType::Int64) {
        indices = cast_on_device(indices, DType::Int64);
    }
    return {vals, indices};
}

std::tuple<Tensor, Tensor, Tensor> fused_ce_fwd_npu(const Tensor& logits, const Tensor& target,
                                                    int64_t ignore_index) {
    TP_CHECK(logits.dim() == 2 && target.dim() == 1 && logits.size(0) == target.size(0),
             "_fused_ce_fwd: expected 2-D logits [R,V] and 1-D target [R]");
    const int64_t V = logits.size(1);
    const int dev = index_of(logits.device());
    const Tensor t =
        target.dtype() == DType::Int64 ? target : cast_on_device(target, DType::Int64);
    Tensor keep = t.ne(Scalar(ignore_index));
    Tensor safe_t = t.clamp(Scalar(int64_t(0)), Scalar(V - 1));
    // Compute row max and target logit directly on input dtype (exact for BF16/FP16/FP32).
    Tensor peak_raw = std::get<0>(logits.max(-1, false));
    Tensor peak =
        peak_raw.dtype() == DType::Float32 ? peak_raw : cast_on_device(peak_raw, DType::Float32);
    Tensor t_raw = logits.gather(1, safe_t.unsqueeze(-1)).squeeze(-1);
    Tensor t_val =
        t_raw.dtype() == DType::Float32 ? t_raw : cast_on_device(t_raw, DType::Float32);

    // Reuse a single Float32 buffer in-place for (logits - peak).exp() instead of
    // allocating 3 full [R, V] Float32 intermediates (3x lower peak HBM on large vocabs).
    Tensor buf =
        logits.dtype() == DType::Float32 ? logits.clone() : cast_on_device(logits, DType::Float32);
    static const OpApi isub_api("aclnnInplaceSub");
    static const OpApi iexp_api("aclnnInplaceExp");
    Tensor total;
    if (isub_api.valid() && iexp_api.valid()) {
        Tensor peak_col = peak.unsqueeze(-1);
        AclArgs args;
        const AclTensorRef br = args.tensor(buf);
        const AclTensorRef pr = args.tensor(peak_col);
        const AclScalarRef one = args.scalar(Scalar(1.0), DType::Float32);
        isub_api.run(dev, br, pr, one);
        iexp_api.run(dev, br);
        total = buf.sum(-1, false);
    } else {
        total = buf.sub(peak.unsqueeze(-1)).exp().sum(-1, false);
    }
    Tensor raw_loss = total.log().add(peak).sub(t_val);
    Tensor tok_loss = Tensor::where(keep, raw_loss, Scalar(0.0));
    Tensor maxes = Tensor::where(keep, peak, Scalar(0.0));
    Tensor sums = Tensor::where(keep, total, Scalar(1.0));
    return {tok_loss, maxes, sums};
}

Tensor fused_ce_bwd_inplace_npu(const Tensor& logits, const Tensor& target, const Tensor& maxes,
                                const Tensor& sums, const Tensor& grad_out, int64_t ignore_index) {
    TP_CHECK(logits.is_contiguous(), "_fused_ce_bwd_inplace: logits must be contiguous");
    const int64_t R = logits.size(0);
    const int64_t V = logits.size(1);
    const int dev = index_of(logits.device());
    const Tensor t =
        target.dtype() == DType::Int64 ? target : cast_on_device(target, DType::Int64);
    const Tensor g =
        grad_out.dtype() == DType::Float32 ? grad_out : cast_on_device(grad_out, DType::Float32);
    Tensor keep_f = cast_on_device(t.ne(Scalar(ignore_index)), DType::Float32);
    Tensor scale = (g.dim() == 0 ? keep_f.mul(g) : g.reshape({R}).mul(keep_f)).unsqueeze(-1);
    Tensor safe_t = t.clamp(Scalar(int64_t(0)), Scalar(V - 1)).unsqueeze(-1);

    // Fast native single-kernel softmax backward for BFloat16 and Float32:
    // avoids allocating a full [R, V] Float32 buffer and cuts HBM traffic ~3.5x.
    // Float16 stays on the Float32 in-place path to avoid subnormal underflow on
    // large vocabularies (V >= 128k).
    static const OpApi softmax_api("aclnnSoftmax");
    static const OpApi imul_api("aclnnInplaceMul");
    if ((logits.dtype() == DType::BFloat16 || logits.dtype() == DType::Float32) &&
        softmax_api.valid() && imul_api.valid()) {
        Tensor probs = empty_on({R, V}, logits.dtype(), dev);
        {
            AclArgs args;
            const AclTensorRef xr = args.tensor(logits);
            const AclTensorRef pr = args.tensor(probs);
            softmax_api.run(dev, xr, int64_t(1), pr);
        }
        Tensor scale_dt =
            logits.dtype() == DType::Float32 ? scale : cast_on_device(scale, logits.dtype());
        {
            AclArgs args;
            const AclTensorRef pr = args.tensor(probs);
            const AclTensorRef sr = args.tensor(scale_dt);
            imul_api.run(dev, pr, sr);
        }
        probs.scatter_add_(1, safe_t, scale_dt.neg());
        const_cast<Tensor&>(logits).copy_(probs);
        return logits;
    }

    Tensor m =
        (maxes.dtype() == DType::Float32 ? maxes : cast_on_device(maxes, DType::Float32))
            .reshape({R, 1});
    Tensor s =
        (sums.dtype() == DType::Float32 ? sums : cast_on_device(sums, DType::Float32))
            .reshape({R, 1});
    // Fold div(s) and mul(scale) into a single [R, 1] vector multiplier (scale / s)
    // and execute sub / exp / mul in-place on a single [R, V] Float32 buffer.
    Tensor factor = scale.div(s);
    static const OpApi isub_api("aclnnInplaceSub");
    static const OpApi iexp_api("aclnnInplaceExp");
    static const OpApi cast_api("aclnnCast");
    Tensor grad =
        logits.dtype() == DType::Float32 ? logits : cast_on_device(logits, DType::Float32);
    if (isub_api.valid() && iexp_api.valid() && imul_api.valid()) {
        AclArgs args;
        const AclTensorRef gr = args.tensor(grad);
        const AclTensorRef mr = args.tensor(m);
        const AclTensorRef fr = args.tensor(factor);
        const AclScalarRef one = args.scalar(Scalar(1.0), DType::Float32);
        isub_api.run(dev, gr, mr, one);
        iexp_api.run(dev, gr);
        imul_api.run(dev, gr, fr);
    } else {
        grad = grad.sub(m).exp().mul(factor);
    }
    grad.scatter_add_(1, safe_t, scale.neg());
    if (logits.dtype() != DType::Float32) {
        aclDataType dst_dt = ACL_DT_UNDEFINED;
        if (cast_api.valid() && acl_dtype_of(logits.dtype(), &dst_dt)) {
            AclArgs args;
            const AclTensorRef sr = args.tensor(grad);
            const AclTensorRef dr = args.tensor(logits);
            cast_api.run(dev, sr, dst_dt, dr);
        } else {
            const_cast<Tensor&>(logits).copy_(cast_on_device(grad, logits.dtype()));
        }
    } else if (grad.data_ptr() != logits.data_ptr()) {
        const_cast<Tensor&>(logits).copy_(grad);
    }
    return logits;
}

// -- Fused Multi-Tensor Optimizers (CANN 9.2 aclnnFusedAdamw / aclnnFusedAdam)

const OpApi& fused_adamw_api() {
    static const OpApi api("aclnnFusedAdamw");
    return api;
}

const OpApi& fused_adam_api() {
    static const OpApi api("aclnnFusedAdam");
    return api;
}

const OpApi& apply_adamw_v2_api() {
    static const OpApi api("aclnnApplyAdamWV2");
    return api;
}

// Convert a scalar tensor (on CPU or NPU) to a 1-element Float32 tensor on ``dev``,
// subtracting 1.0 when ``sub_one`` is true (because CANN aclnnFusedAdamw and
// aclnnApplyAdamWV2 internally compute step + 1, while TensorPlay's adam.py
// increments state_steps before invoking _fused_adamw_).
Tensor make_device_step_f32(const Tensor& step, int dev_idx, bool sub_one) {
    if (!sub_one && step.device().is_privateuse1() && step.dtype() == DType::Float32 &&
        step.is_contiguous() && step.numel() == 1) {
        return step.dim() == 1 ? step : step.reshape({1});
    }
    double val = 1.0;
    if (step.device().is_cpu()) {
        if (step.dtype() == DType::Float32) {
            val = static_cast<double>(*static_cast<const float*>(step.data_ptr()));
        } else if (step.dtype() == DType::Int64) {
            val = static_cast<double>(*static_cast<const int64_t*>(step.data_ptr()));
        } else if (step.dtype() == DType::Float64) {
            val = *static_cast<const double*>(step.data_ptr());
        } else {
            val = step.to(DType::Float32).item().to<double>();
        }
        if (sub_one) val = std::max(0.0, val - 1.0);
    } else {
        Tensor s = step.dtype() == DType::Float32 ? step : cast_on_device(step, DType::Float32);
        if (sub_one) s = s.sub(Scalar(1.0));
        return s.is_contiguous() ? s.reshape({1}) : contiguous_on_device(s).reshape({1});
    }
    static std::mutex mu;
    static Tensor* cached_step = new Tensor();
    static int cached_dev = -1;
    static double cached_val = -1.0;
    std::lock_guard<std::mutex> lock(mu);
    if (cached_step->defined() && cached_dev == dev_idx && cached_val == val) {
        return *cached_step;
    }
    Tensor out = empty_on({1}, DType::Float32, dev_idx);
    static const OpApi fill("aclnnInplaceFillScalar");
    AclArgs args;
    fill.run(dev_idx, args.tensor(out), args.scalar(Scalar(val), DType::Float32));
    *cached_step = out;
    cached_dev = dev_idx;
    cached_val = val;
    return *cached_step;
}

bool prepare_device_steps(const std::vector<Tensor>& state_steps, int dev_idx, bool sub_one,
                          std::vector<Tensor>& out_steps) {
    out_steps.clear();
    out_steps.reserve(state_steps.size());
    // Fast path: all CPU scalar float32 steps share the same step count (common case).
    bool all_cpu_f32_same = !state_steps.empty() && state_steps[0].device().is_cpu() &&
                            state_steps[0].dtype() == DType::Float32 &&
                            state_steps[0].numel() == 1;
    float first_val = 0.0f;
    if (all_cpu_f32_same) {
        first_val = *static_cast<const float*>(state_steps[0].data_ptr());
        for (size_t i = 1; i < state_steps.size(); ++i) {
            if (!state_steps[i].device().is_cpu() || state_steps[i].dtype() != DType::Float32 ||
                state_steps[i].numel() != 1 ||
                *static_cast<const float*>(state_steps[i].data_ptr()) != first_val) {
                all_cpu_f32_same = false;
                break;
            }
        }
    }
    if (all_cpu_f32_same) {
        Tensor shared = make_device_step_f32(state_steps[0], dev_idx, sub_one);
        out_steps.assign(state_steps.size(), shared);
        return true;
    }
    // Fast path for NPU state_steps: batch ``step - 1`` in one multi-tensor
    // foreach launch instead of N separate scalar-sub launches.
    if (sub_one && !state_steps.empty()) {
        bool all_npu_f32 = true;
        for (const Tensor& st : state_steps) {
            if (!st.device().is_privateuse1() || index_of(st.device()) != dev_idx ||
                st.dtype() != DType::Float32 || !st.is_contiguous() || st.numel() != 1) {
                all_npu_f32 = false;
                break;
            }
        }
        if (all_npu_f32) {
            std::vector<Tensor> views;
            views.reserve(state_steps.size());
            for (const Tensor& st : state_steps) {
                views.push_back(st.dim() == 1 ? st : st.reshape({1}));
            }
            out_steps = Tensor::_foreach_sub(views, Scalar(1.0));
            return true;
        }
    }
    for (const Tensor& st : state_steps) {
        out_steps.push_back(make_device_step_f32(st, dev_idx, sub_one));
    }
    return true;
}

void fused_adamw_npu_impl(std::vector<Tensor> self, std::vector<Tensor> grads,
                          std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
                          std::vector<Tensor> max_exp_avg_sqs,
                          const std::vector<Tensor>& state_steps, double lr, double beta1,
                          double beta2, double weight_decay, double eps, bool amsgrad,
                          bool maximize, const std::optional<Tensor>& grad_scale,
                          const std::optional<Tensor>& found_inf, bool /*exact*/) {
    if (self.empty()) return;
    const size_t n = self.size();
    TP_CHECK(grads.size() == n && exp_avgs.size() == n && exp_avg_sqs.size() == n &&
                 state_steps.size() == n && (!amsgrad || max_exp_avg_sqs.size() == n),
             "_fused_adamw_: tensor list sizes must match");

    const int dev_idx = index_of(self[0].device());
    const DType dt = self[0].dtype();
    const bool list_ok = is_native_float(dt) && self[0].device().is_privateuse1();
    bool homogeneous = list_ok;
    if (homogeneous) {
        for (size_t i = 0; i < n; ++i) {
            if (!self[i].device().is_privateuse1() || index_of(self[i].device()) != dev_idx ||
                self[i].dtype() != dt || grads[i].dtype() != dt || exp_avgs[i].dtype() != dt ||
                exp_avg_sqs[i].dtype() != dt || self[i].dim() > kMaxAclDims ||
                (amsgrad && max_exp_avg_sqs[i].dtype() != dt)) {
                homogeneous = false;
                break;
            }
        }
    }

    if (homogeneous && fused_adamw_api().valid()) {
        // Filter out empty tensors and route numel == 1 scalar/singleton params
        // out of the multi-tensor aclnnFusedAdamw batch: CANN 9.2 aclnnFusedAdamw
        // refuses to cache its executor (stored=0, ~4.7 ms/step miss) whenever
        // ANY tensor in the list has numel == 1 (e.g. Linear(D, 1).bias).
        // Keeping numel >= 2 tensors in aclnnFusedAdamw (as zero-copy 2-D
        // [1, numel] views) achieves 100% executor cache hits (~0.03 ms), while
        // the rare numel == 1 params run via aclnnApplyAdamWV2 (or an isolated
        // tiny aclnnFusedAdamw batch when grad_scale/found_inf is present).
        std::vector<Tensor> p_list, g_list, m_list, v_list, mv_list, st_raw;
        std::vector<size_t> scalar_idxs;
        p_list.reserve(n);
        g_list.reserve(n);
        m_list.reserve(n);
        v_list.reserve(n);
        mv_list.reserve(n);
        st_raw.reserve(n);
        auto norm_nd = [](const Tensor& t) -> Tensor {
            if (t.is_contiguous()) return t.view({1, t.numel()});
            if (t.dim() >= 2) return t;
            return t.reshape({1, t.numel()});
        };
        for (size_t i = 0; i < n; ++i) {
            const int64_t ne = self[i].numel();
            if (ne == 0) continue;
            if (ne == 1) {
                scalar_idxs.push_back(i);
                continue;
            }
            p_list.push_back(norm_nd(self[i]));
            g_list.push_back(norm_nd(grads[i]));
            m_list.push_back(norm_nd(exp_avgs[i]));
            v_list.push_back(norm_nd(exp_avg_sqs[i]));
            mv_list.push_back(norm_nd(amsgrad ? max_exp_avg_sqs[i] : exp_avg_sqs[i]));
            st_raw.push_back(state_steps[i]);
        }
        if (p_list.empty() && scalar_idxs.empty()) return;

        std::optional<Tensor> gs_opt;
        if (grad_scale.has_value() && grad_scale->defined()) {
            Tensor gs = grad_scale->device().is_privateuse1()
                            ? *grad_scale
                            : grad_scale->to(Device(DeviceType::PrivateUse1, dev_idx));
            gs_opt = gs.dtype() == DType::Float32 ? gs : cast_on_device(gs, DType::Float32);
        }
        std::optional<Tensor> fi_opt;
        if (found_inf.has_value() && found_inf->defined()) {
            Tensor fi = found_inf->device().is_privateuse1()
                            ? *found_inf
                            : found_inf->to(Device(DeviceType::PrivateUse1, dev_idx));
            fi_opt = fi.dtype() == DType::Float32 ? fi : cast_on_device(fi, DType::Float32);
        }

        // CANN's executor cache AddTensorAddrToCachedList caps at 1024 tensor
        // addresses per launch (6 lists * 128 = 768 <= 1024, leaving room for
        // optional gradScale/foundInf), so chunking at 128 keeps 100% executor
        // cache hits (~0.07 ms/chunk vs ~9.8 ms uncached!).
        constexpr size_t kChunk = 128;
        bool launched = true;
        if (!p_list.empty()) {
            std::vector<Tensor> st_dev;
            prepare_device_steps(st_raw, dev_idx, /*sub_one=*/true, st_dev);
            try {
                for (size_t off = 0; off < p_list.size(); off += kChunk) {
                    const size_t cnt = std::min(kChunk, p_list.size() - off);
                    std::vector<Tensor> pb(p_list.begin() + static_cast<ptrdiff_t>(off),
                                           p_list.begin() + static_cast<ptrdiff_t>(off + cnt));
                    std::vector<Tensor> gb(g_list.begin() + static_cast<ptrdiff_t>(off),
                                           g_list.begin() + static_cast<ptrdiff_t>(off + cnt));
                    std::vector<Tensor> mb(m_list.begin() + static_cast<ptrdiff_t>(off),
                                           m_list.begin() + static_cast<ptrdiff_t>(off + cnt));
                    std::vector<Tensor> vb(v_list.begin() + static_cast<ptrdiff_t>(off),
                                           v_list.begin() + static_cast<ptrdiff_t>(off + cnt));
                    std::vector<Tensor> mvb(mv_list.begin() + static_cast<ptrdiff_t>(off),
                                            mv_list.begin() + static_cast<ptrdiff_t>(off + cnt));
                    std::vector<Tensor> stb(st_dev.begin() + static_cast<ptrdiff_t>(off),
                                            st_dev.begin() + static_cast<ptrdiff_t>(off + cnt));
                    AclArgs args;
                    fused_adamw_api().run(dev_idx,
                                          args.tensor_list(pb),
                                          args.tensor_list(gb),
                                          args.tensor_list(mb),
                                          args.tensor_list(vb),
                                          args.tensor_list(mvb),
                                          args.tensor_list(stb),
                                          args.maybe_tensor(gs_opt),
                                          args.maybe_tensor(fi_opt),
                                          lr, beta1, beta2, weight_decay, eps, amsgrad, maximize);
                }
            } catch (const std::exception& e) {
                if (const char* dbg = std::getenv("TP_NPU_DEBUG_ADAMW"); dbg && dbg[0] == '1') {
                    std::fprintf(stderr, "[tp-npu] aclnnFusedAdamw failed: %s\n", e.what());
                }
                launched = false;
            }
        }
        if (launched && !scalar_idxs.empty()) {
            std::vector<Tensor> sc_raw;
            sc_raw.reserve(scalar_idxs.size());
            for (size_t idx : scalar_idxs) sc_raw.push_back(state_steps[idx]);
            std::vector<Tensor> sc_dev;
            prepare_device_steps(sc_raw, dev_idx, /*sub_one=*/true, sc_dev);
            if (!gs_opt.has_value() && !fi_opt.has_value() && apply_adamw_v2_api().valid()) {
                auto norm_1d = [](const Tensor& t) -> Tensor {
                    if (t.dim() >= 1) return t;
                    return t.view({1});
                };
                for (size_t j = 0; j < scalar_idxs.size(); ++j) {
                    const size_t idx = scalar_idxs[j];
                    std::optional<Tensor> mv =
                        amsgrad ? std::optional<Tensor>(norm_1d(max_exp_avg_sqs[idx]))
                                : std::nullopt;
                    AclArgs args;
                    apply_adamw_v2_api().run(dev_idx,
                                             args.tensor(norm_1d(self[idx])),
                                             args.tensor(norm_1d(exp_avgs[idx])),
                                             args.tensor(norm_1d(exp_avg_sqs[idx])),
                                             args.maybe_tensor(mv),
                                             args.tensor(norm_1d(grads[idx])),
                                             args.tensor(sc_dev[j]),
                                             static_cast<float>(lr),
                                             static_cast<float>(beta1),
                                             static_cast<float>(beta2),
                                             static_cast<float>(weight_decay),
                                             static_cast<float>(eps),
                                             amsgrad,
                                             maximize);
                }
            } else {
                std::vector<Tensor> sp, sg, sm, sv, smv;
                sp.reserve(scalar_idxs.size());
                sg.reserve(scalar_idxs.size());
                sm.reserve(scalar_idxs.size());
                sv.reserve(scalar_idxs.size());
                smv.reserve(scalar_idxs.size());
                for (size_t idx : scalar_idxs) {
                    sp.push_back(norm_nd(self[idx]));
                    sg.push_back(norm_nd(grads[idx]));
                    sm.push_back(norm_nd(exp_avgs[idx]));
                    sv.push_back(norm_nd(exp_avg_sqs[idx]));
                    smv.push_back(norm_nd(amsgrad ? max_exp_avg_sqs[idx] : exp_avg_sqs[idx]));
                }
                AclArgs args;
                fused_adamw_api().run(dev_idx,
                                      args.tensor_list(sp),
                                      args.tensor_list(sg),
                                      args.tensor_list(sm),
                                      args.tensor_list(sv),
                                      args.tensor_list(smv),
                                      args.tensor_list(sc_dev),
                                      args.maybe_tensor(gs_opt),
                                      args.maybe_tensor(fi_opt),
                                      lr, beta1, beta2, weight_decay, eps, amsgrad, maximize);
            }
        }
        if (launched) return;
    }

    // Fallback: per-tensor CANN 9.2 aclnnApplyAdamWV2 when grad_scale/found_inf absent.
    if (homogeneous && apply_adamw_v2_api().valid() &&
        !(grad_scale.has_value() && grad_scale->defined()) &&
        !(found_inf.has_value() && found_inf->defined())) {
        std::vector<Tensor> st_dev;
        prepare_device_steps(state_steps, dev_idx, /*sub_one=*/true, st_dev);
        for (size_t i = 0; i < n; ++i) {
            if (self[i].numel() == 0) continue;
            std::optional<Tensor> mv =
                amsgrad ? std::optional<Tensor>(max_exp_avg_sqs[i]) : std::nullopt;
            AclArgs args;
            apply_adamw_v2_api().run(dev_idx,
                                     args.tensor(self[i]),
                                     args.tensor(exp_avgs[i]),
                                     args.tensor(exp_avg_sqs[i]),
                                     args.maybe_tensor(mv),
                                     args.tensor(grads[i]),
                                     args.tensor(st_dev[i]),
                                     static_cast<float>(lr),
                                     static_cast<float>(beta1),
                                     static_cast<float>(beta2),
                                     static_cast<float>(weight_decay),
                                     static_cast<float>(eps),
                                     amsgrad,
                                     maximize);
        }
        return;
    }

    cpu_fallback::Kernel<"_fused_adamw_", sig::_fused_adamw_>::call(
        self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2,
        weight_decay, eps, amsgrad, maximize, grad_scale, found_inf, false);
}

void fused_adamw_tensor_lr_npu_impl(std::vector<Tensor> self, std::vector<Tensor> grads,
                                    std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
                                    std::vector<Tensor> max_exp_avg_sqs,
                                    const std::vector<Tensor>& state_steps, const Tensor& lr,
                                    double beta1, double beta2, double weight_decay, double eps,
                                    bool amsgrad, bool maximize,
                                    const std::optional<Tensor>& grad_scale,
                                    const std::optional<Tensor>& found_inf, bool exact) {
    const double lr_val = lr.device().is_cpu() ? lr.to(DType::Float64).item().to<double>()
                                               : lr.to(Device(DeviceType::CPU)).to(DType::Float64).item().to<double>();
    fused_adamw_npu_impl(std::move(self), std::move(grads), std::move(exp_avgs),
                         std::move(exp_avg_sqs), std::move(max_exp_avg_sqs), state_steps, lr_val,
                         beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf,
                         exact);
}

void fused_adam_npu_impl(std::vector<Tensor> self, std::vector<Tensor> grads,
                         std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
                         std::vector<Tensor> max_exp_avg_sqs,
                         const std::vector<Tensor>& state_steps, double lr, double beta1,
                         double beta2, double weight_decay, double eps, bool amsgrad,
                         bool maximize, const std::optional<Tensor>& grad_scale,
                         const std::optional<Tensor>& found_inf, bool exact) {
    // When weight_decay == 0, Adam and AdamW are mathematically identical, so
    // CANN 9.2 aclnnFusedAdamw executes Adam in a single multi-tensor NPU kernel!
    if (weight_decay == 0.0) {
        fused_adamw_npu_impl(std::move(self), std::move(grads), std::move(exp_avgs),
                             std::move(exp_avg_sqs), std::move(max_exp_avg_sqs), state_steps, lr,
                             beta1, beta2, 0.0, eps, amsgrad, maximize, grad_scale, found_inf,
                             exact);
        return;
    }
    // Coupled L2 weight decay: g_eff = g + wd * p (or -wd * p if maximize), then aclnnFusedAdamw(wd=0).
    if (!self.empty() && self[0].device().is_privateuse1() &&
        !(grad_scale.has_value() && grad_scale->defined()) &&
        !(found_inf.has_value() && found_inf->defined())) {
        std::vector<Tensor> eff_grads;
        eff_grads.reserve(grads.size());
        const Scalar wd_s(maximize ? -weight_decay : weight_decay);
        for (size_t i = 0; i < grads.size(); ++i) {
            eff_grads.push_back(grads[i].add(self[i], wd_s));
        }
        fused_adamw_npu_impl(std::move(self), std::move(eff_grads), std::move(exp_avgs),
                             std::move(exp_avg_sqs), std::move(max_exp_avg_sqs), state_steps, lr,
                             beta1, beta2, 0.0, eps, amsgrad, maximize, grad_scale, found_inf,
                             exact);
        return;
    }
    cpu_fallback::Kernel<"_fused_adam_", sig::_fused_adam_>::call(
        self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2,
        weight_decay, eps, amsgrad, maximize, grad_scale, found_inf, exact);
}

void fused_adam_tensor_lr_npu_impl(std::vector<Tensor> self, std::vector<Tensor> grads,
                                   std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
                                   std::vector<Tensor> max_exp_avg_sqs,
                                   const std::vector<Tensor>& state_steps, const Tensor& lr,
                                   double beta1, double beta2, double weight_decay, double eps,
                                   bool amsgrad, bool maximize,
                                   const std::optional<Tensor>& grad_scale,
                                   const std::optional<Tensor>& found_inf, bool exact) {
    const double lr_val = lr.device().is_cpu() ? lr.to(DType::Float64).item().to<double>()
                                               : lr.to(Device(DeviceType::CPU)).to(DType::Float64).item().to<double>();
    fused_adam_npu_impl(std::move(self), std::move(grads), std::move(exp_avgs),
                        std::move(exp_avg_sqs), std::move(max_exp_avg_sqs), state_steps, lr_val,
                        beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf,
                        exact);
}

// ============================================================================
// Native Fused SGD (CANN 9.1+ aclnnFusedSgd)
// ============================================================================

const OpApi& fused_sgd_api() {
    static const OpApi api("aclnnFusedSgd");
    return api;
}

void fused_sgd_npu_impl(
    std::vector<Tensor> self, std::vector<Tensor> grads,
    std::vector<Tensor> momentum_buffer_list, double weight_decay,
    double momentum, double lr, double dampening, bool nesterov,
    bool maximize, bool is_first_step,
    const std::optional<Tensor>& grad_scale,
    const std::optional<Tensor>& found_inf) {
    const size_t n = self.size();
    if (n == 0) return;
    TP_CHECK(grads.size() == n, "_fused_sgd_: params and grads list sizes must match");
    const bool has_mom = (momentum != 0.0) && !momentum_buffer_list.empty();
    if (has_mom) {
        TP_CHECK(momentum_buffer_list.size() == n,
                 "_fused_sgd_: momentum_buffer_list size must match params");
    }

    const int dev_idx = self[0].device().is_privateuse1() ? index_of(self[0].device()) : -1;
    const DType dt = self[0].dtype();
    bool native_ok = (dev_idx >= 0) && is_native_float(dt) && fused_sgd_api().valid() &&
                     !(found_inf.has_value() && found_inf->defined());
    if (native_ok && grad_scale.has_value() && grad_scale->defined()) {
        native_ok = grad_scale->device().is_privateuse1() &&
                    index_of(grad_scale->device()) == dev_idx &&
                    grad_scale->dtype() == DType::Float32;
    }
    if (native_ok) {
        for (size_t i = 0; i < n; ++i) {
            if (!self[i].device().is_privateuse1() || index_of(self[i].device()) != dev_idx ||
                !grads[i].device().is_privateuse1() || index_of(grads[i].device()) != dev_idx ||
                self[i].dtype() != dt || grads[i].dtype() != dt ||
                !self[i].is_contiguous() || !grads[i].is_contiguous()) {
                native_ok = false;
                break;
            }
            if (has_mom) {
                if (!momentum_buffer_list[i].defined() ||
                    !momentum_buffer_list[i].device().is_privateuse1() ||
                    index_of(momentum_buffer_list[i].device()) != dev_idx ||
                    momentum_buffer_list[i].dtype() != dt ||
                    !momentum_buffer_list[i].is_contiguous()) {
                    native_ok = false;
                    break;
                }
            }
        }
    }

    if (native_ok) {
        auto norm_nd = [](const Tensor& t) -> Tensor {
            return t.dim() >= 1 ? t : t.view({1});
        };
        std::optional<Tensor> gs_opt =
            (grad_scale.has_value() && grad_scale->defined()) ? grad_scale : std::nullopt;
        constexpr size_t kMaxListChunk = 48;
        size_t pos = 0;
        while (pos < n) {
            std::vector<Tensor> cp, cg, cm;
            cp.reserve(kMaxListChunk);
            cg.reserve(kMaxListChunk);
            if (has_mom) cm.reserve(kMaxListChunk);
            while (pos < n && cp.size() < kMaxListChunk) {
                if (self[pos].numel() > 0) {
                    cp.push_back(norm_nd(self[pos]));
                    cg.push_back(norm_nd(grads[pos]));
                    if (has_mom) cm.push_back(norm_nd(momentum_buffer_list[pos]));
                }
                ++pos;
            }
            if (cp.empty()) continue;
            AclArgs args;
            const AclTensorListRef pr = args.tensor_list(cp);
            const AclTensorListRef gr = args.tensor_list(cg);
            const AclTensorListRef mr = has_mom ? args.tensor_list(cm) : AclTensorListRef{};
            const AclMaybeTensorRef gsr = args.maybe_tensor(gs_opt);
            fused_sgd_api().run(dev_idx, pr, gr, mr, gsr,
                                static_cast<float>(weight_decay),
                                static_cast<float>(momentum),
                                static_cast<float>(lr),
                                static_cast<float>(dampening),
                                nesterov, maximize, is_first_step);
        }
        return;
    }

    cpu_fallback::Kernel<"_fused_sgd_", sig::_fused_sgd_>::call(
        self, grads, momentum_buffer_list, weight_decay, momentum, lr, dampening,
        nesterov, maximize, is_first_step, grad_scale, found_inf);
}

void fused_sgd_tensor_lr_npu_impl(
    std::vector<Tensor> self, std::vector<Tensor> grads,
    std::vector<Tensor> momentum_buffer_list, double weight_decay,
    double momentum, const Tensor& lr, double dampening, bool nesterov,
    bool maximize, bool is_first_step,
    const std::optional<Tensor>& grad_scale,
    const std::optional<Tensor>& found_inf) {
    const double lr_val =
        lr.device().is_cpu()
            ? lr.to(DType::Float64).item().to<double>()
            : lr.to(Device(DeviceType::CPU)).to(DType::Float64).item().to<double>();
    fused_sgd_npu_impl(std::move(self), std::move(grads), std::move(momentum_buffer_list),
                       weight_decay, momentum, lr_val, dampening, nesterov, maximize,
                       is_first_step, grad_scale, found_inf);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUFusionKernels) {
    m.impl("add_relu", static_cast<sig::add_relu*>(&add_relu_kernel));
    m.impl("scaled_dot_product_attention",
           static_cast<sig::scaled_dot_product_attention*>(&sdpa_kernel));
    m.impl("silu_mul", static_cast<sig::silu_mul*>(&silu_mul_kernel));
    m.impl("fused_swiglu", static_cast<sig::fused_swiglu*>(&fused_swiglu_kernel));
    m.impl("silu_and_mul", static_cast<sig::silu_and_mul*>(&silu_and_mul_kernel));
    m.impl("silu_mul_backward", static_cast<sig::silu_mul_backward*>(&silu_mul_backward_kernel));
    m.impl("fused_swiglu_backward",
           static_cast<sig::fused_swiglu_backward*>(&fused_swiglu_backward_kernel));
    m.impl("silu_and_mul_backward",
           static_cast<sig::silu_and_mul_backward*>(&silu_and_mul_backward_kernel));
    m.impl("_physics_slice_aggregate", &physics_slice_aggregate_npu);
    m.impl("_physics_slice_aggregate_backward", &physics_slice_aggregate_backward_npu);
    m.impl("_knn_search", &knn_search_npu);
    m.impl("_fused_ce_fwd", &fused_ce_fwd_npu);
    m.impl("_fused_ce_bwd_inplace", &fused_ce_bwd_inplace_npu);
    m.impl("_fused_adamw_", static_cast<sig::_fused_adamw_*>(&fused_adamw_npu_impl));
    m.impl("_fused_adamw_.tensor_lr",
           static_cast<sig::_fused_adamw___tensor_lr*>(&fused_adamw_tensor_lr_npu_impl));
    m.impl("_fused_adam_", static_cast<sig::_fused_adam_*>(&fused_adam_npu_impl));
    m.impl("_fused_adam_.tensor_lr",
           static_cast<sig::_fused_adam___tensor_lr*>(&fused_adam_tensor_lr_npu_impl));
    m.impl("_fused_sgd_", static_cast<sig::_fused_sgd_*>(&fused_sgd_npu_impl));
    m.impl("_fused_sgd_.tensor_lr",
           static_cast<sig::_fused_sgd___tensor_lr*>(&fused_sgd_tensor_lr_npu_impl));
}

} // namespace npu
} // namespace tensorplay
