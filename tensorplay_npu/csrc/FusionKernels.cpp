// Fused elementwise + normalization operators through the Ascend operator
// library: add_relu, add_rms_norm, add_layer_norm.  These combine a binary
// op with a normalization or activation in a single kernel, saving a
// device round-trip on the inference hot path.  Attention joins them as a
// composition of ordinary operators rather than a fused kernel: the products,
// the mask and the row-wise softmax are already on the device, and writing
// them out keeps the arithmetic in one readable place.

#include <array>
#include <cmath>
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

Tensor add_rms_norm_kernel(const Tensor& self, const Tensor& other, const Tensor& gamma,
                           double epsilon) {
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        !gamma.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        self.dtype() != other.dtype() || self.dtype() != gamma.dtype() ||
        self.dim() > kMaxAclDims || has_negative_stride(self) ||
        has_negative_stride(other) || has_negative_stride(gamma) ||
        !add_rms_norm_api().valid()) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor y = empty_on(shape, dtype, index);
    Tensor rstd = empty_on(shape, dtype, index);
    if (y.numel() == 0) return y;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef gr = args.tensor(gamma);
    const AclTensorRef yr = args.tensor(y);
    const AclTensorRef rr = args.tensor(rstd);
    add_rms_norm_api().run(index, sr, or_, gr, epsilon, yr, rr, AclTensorRef());
    return y;
}

// -- add_layer_norm ----------------------------------------------------------

const OpApi& add_layer_norm_api() {
    static const OpApi api("aclnnAddLayerNorm");
    return api;
}

Tensor add_layer_norm_kernel(const Tensor& self, const Tensor& other, const Tensor& gamma,
                             const Tensor& beta, double epsilon) {
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        !gamma.device().is_privateuse1() || !beta.device().is_privateuse1() ||
        !is_native_float(self.dtype()) || self.dtype() != other.dtype() ||
        self.dtype() != gamma.dtype() || self.dtype() != beta.dtype() ||
        self.dim() > kMaxAclDims || has_negative_stride(self) ||
        has_negative_stride(other) || has_negative_stride(gamma) ||
        has_negative_stride(beta) || !add_layer_norm_api().valid()) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const DType dtype = self.dtype();
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.empty() || shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"add_relu", sig::add_relu>::call(self, other);
    }
    const int index = index_of(self.device());
    Tensor y = empty_on(shape, dtype, index);
    Tensor mean = empty_on(shape, dtype, index);
    Tensor rstd = empty_on(shape, dtype, index);
    if (y.numel() == 0) return y;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef or_ = args.tensor(other);
    const AclTensorRef gr = args.tensor(gamma);
    const AclTensorRef br = args.tensor(beta);
    const AclTensorRef yr = args.tensor(y);
    const AclTensorRef mr = args.tensor(mean);
    const AclTensorRef rr = args.tensor(rstd);
    add_layer_norm_api().run(index, sr, or_, gr, br, static_cast<aclTensor*>(nullptr),
                             epsilon, false, yr, mr, rr, AclTensorRef());
    return y;
}

// -- scaled dot product attention --------------------------------------------

// The attention itself is a handful of ordinary device operators: the two
// products bracket a row-wise softmax, and the two scale factors multiply the
// query and the key so their product carries the requested scale.  A causal
// order or a boolean mask turns into the additive form the softmax reads: a
// lower triangle of ones taken to the logarithm is zero on the kept side and
// negative infinity on the masked side.
bool sdpa_native(const Tensor& query, const Tensor& key, const Tensor& value,
                 const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
                 bool enable_gqa) {
    auto on = [](const Tensor& t) {
        return t.device().is_privateuse1() && is_native_float(t.dtype()) &&
               t.dim() == 4 && !has_negative_stride(t) && t.numel() > 0;
    };
    if (!on(query) || !on(key) || !on(value)) return false;
    if (query.dtype() != key.dtype() || query.dtype() != value.dtype()) return false;
    // A dropout draws from a generator whose state advances with every call;
    // repeating one mask would make every step drop the same entries, so those
    // cases keep the host implementation.
    if (dropout_p != 0.0) return false;
    const std::vector<int64_t> q = query.sizes().vec();
    const std::vector<int64_t> k = key.sizes().vec();
    const std::vector<int64_t> v = value.sizes().vec();
    // Shapes the host rejects are left to it, so that the two agree on what is
    // an error rather than on the wording of the check.
    if (k != v || q[0] != k[0] || q[3] != k[3] || q[3] == 0) return false;
    if (enable_gqa ? (k[1] <= 0 || q[1] % k[1] != 0) : (q[1] != k[1])) return false;
    if (attn_mask.has_value() && !attn_mask->defined()) return false;
    // A causal order together with an explicit mask is refused; the host path
    // raises that refusal, so the pair stays with it.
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

// A row whose entries are all masked out has no softmax: it is reported as
// zeros instead of a not-a-number, and the row maximum is replaced by a finite
// pivot so the exponentiation stays defined.
Tensor sdpa_safe_softmax(const Tensor& scores) {
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const Tensor row_max = Tensor::amax(scores, {-1}, true);
    const Tensor pivot = Tensor::where(row_max.eq(Scalar(neg_inf)), Scalar(0.0), row_max);
    const Tensor shifted = scores.sub(pivot).exp();
    const Tensor total = shifted.sum({-1}, true, DType::Undefined);
    return Tensor::where(total.eq(Scalar(0.0)), Scalar(0.0), shifted.div(total));
}

// The fused forward computes the two products, the mask and the row-wise
// softmax in one kernel.  Its mask is a flag that marks the excluded
// positions, so a causal order is described by one shared compressed pattern
// and an explicit flag travels complemented (the operator's reading is the
// opposite of the reference one, where a set flag keeps the position).
const OpApi& flash_attention_api() {
    static const OpApi api("aclnnPromptFlashAttentionV3");
    return api;
}

// The training-domain spelling of the same forward; it carries the row-wise
// softmax statistics as companions rather than keeping them inside.
const OpApi& flash_score_api() {
    static const OpApi api("aclnnFlashAttentionScore");
    return api;
}

// The compressed description of the causal order: the flag of the upper
// triangle, which is where a set flag excludes the position.  It is the same
// for every call, so it is built once per device for the process lifetime.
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

// The flag mask in one of the layouts the fused kernel reads, complemented.
std::optional<Tensor> flash_flag_mask(const Tensor& mask, int64_t batch, int64_t rows,
                                      int64_t cols, int index) {
    if (mask.dtype() != DType::Bool || has_negative_stride(mask) || !mask.is_contiguous()) {
        return std::nullopt;
    }
    const std::vector<int64_t> sizes = mask.sizes().vec();
    std::vector<int64_t> shape;
    if (sizes.size() == 2 && sizes[0] == rows && sizes[1] == cols) {
        shape = {1, 1, rows, cols};
    } else if (sizes.size() == 3 && sizes[1] == rows && sizes[2] == cols &&
               (sizes[0] == batch || sizes[0] == 1)) {
        shape = {sizes[0], 1, rows, cols};
    } else if (sizes.size() == 4 && sizes[2] == rows && sizes[3] == cols &&
               sizes[1] == 1 && (sizes[0] == batch || sizes[0] == 1)) {
        shape = sizes;
    } else {
        return std::nullopt;
    }
    const Tensor reshaped = mask.reshape(shape);
    return reshaped.logical_not();
}

// One of the two companion buffers of the fused forward, kept per shape and
// device for the process lifetime.
Tensor& flash_stats(int which, int64_t batch, int64_t heads, int64_t rows, int index) {
    struct Entry {
        int64_t batch = 0, heads = 0, rows = 0;
        Tensor tensor;
    };
    static std::mutex lock;
    static std::vector<std::array<Entry, 2>>* entries = new std::vector<std::array<Entry, 2>>();
    std::lock_guard<std::mutex> guard(lock);
    if (static_cast<int>(entries->size()) <= index) entries->resize(index + 1);
    Entry& entry = (*entries)[index][which];
    if (!entry.tensor.defined() || entry.batch != batch || entry.heads != heads ||
        entry.rows != rows) {
        entry.tensor = empty_on({batch, heads, rows, 8}, DType::Float32, index);
        entry.batch = batch;
        entry.heads = heads;
        entry.rows = rows;
    }
    return entry.tensor;
}

std::optional<Tensor> sdpa_flash(const Tensor& query, const Tensor& key, const Tensor& value,
                                 const std::optional<Tensor>& attn_mask, double dropout_p,
                                 bool is_causal, std::optional<double> scale, bool enable_gqa) {
    const OpApi& api = flash_attention_api();
    auto on = [](const Tensor& t) {
        return t.device().is_privateuse1() && t.dim() == 4 && t.is_contiguous() &&
               !has_negative_stride(t) && t.numel() > 0;
    };
    if (!on(query) || !on(key) || !on(value)) return std::nullopt;

    const DType dtype = query.dtype();
    const bool single = dtype == DType::Float32;
    if (!single && dtype != DType::Float16 && dtype != DType::BFloat16) return std::nullopt;
    if (key.dtype() != dtype || value.dtype() != dtype) return std::nullopt;
    if (dropout_p != 0.0) return std::nullopt;
    if (key.sizes().vec() != value.sizes().vec()) return std::nullopt;
    const int64_t batch = query.sizes()[0];
    const int64_t heads = query.sizes()[1];
    const int64_t rows = query.sizes()[2];
    const int64_t head_dim = query.sizes()[3];
    const int64_t kv_heads = key.sizes()[1];
    const int64_t cols = key.sizes()[2];
    if (batch <= 0 || heads <= 0 || rows <= 0 || cols <= 0) return std::nullopt;
    if (head_dim <= 0 || head_dim > 768) return std::nullopt;
    if (key.sizes()[0] != batch || key.sizes()[3] != head_dim) return std::nullopt;
    if (kv_heads <= 0 || heads % kv_heads != 0) return std::nullopt;
    if (!enable_gqa && kv_heads != heads) return std::nullopt;
    // An explicit mask together with a causal order is a refusal in the
    // reference; that pair stays with the path that raises it.
    const bool has_mask = attn_mask.has_value() && attn_mask->defined();
    if (is_causal && has_mask) return std::nullopt;
    // The fused entries read head widths in whole 16-element units.  The
    // single-precision spelling is one of them, it keeps its row statistics in
    // single precision.
    if (head_dim % 16 != 0) return std::nullopt;
    const double weight =
        scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(head_dim));
    const int index = index_of(query.device());
    int64_t sparse_mode = 0;
    int64_t pre_tokens = 2147483647;
    int64_t next_tokens = 2147483647;
    Tensor flag;
    if (is_causal) {
        // The compressed pattern travels with the order, as the reference
        // hands both to the same call.
        sparse_mode = 2;
        next_tokens = 0;
        flag = causal_flag_mask(index);
    } else if (has_mask) {
        auto complemented = flash_flag_mask(*attn_mask, batch, rows, cols, index);
        if (!complemented) return std::nullopt;
        sparse_mode = 1;
        flag = *complemented;
    }
    Tensor out = empty_on(query.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    static char layout[] = "BNSD";
    if (!api.valid()) return std::nullopt;
    // A mask on a multi-row query asks the fused entry for its exact mode.
    const int64_t inner_precise = (!is_causal && rows > 1 && has_mask) ? 2 : 0;
    // The training-domain spelling of the same fusion keeps the row-wise
    // statistics as companions and takes the same pattern arguments.  Both
    // spellings compute the same product, so the faster one is picked at run
    // time: TP_NPU_SDPA=pfa moves to the inference entry.
    static const bool prefer_pfa = [] {
        const char* env = std::getenv("TP_NPU_SDPA");
        return env != nullptr && env[0] == 'p' && env[1] == 'f';
    }();
    if (!prefer_pfa && kv_heads == heads && flash_score_api().valid()) {
        const OpApi& score = flash_score_api();
        // The row statistics are companions of the fused forward that nothing
        // here reads, so one pair per shape serves every call that wants it:
        // the launches share a stream, and a caller that did read them would
        // still see its own call's values.
        Tensor& softmax_max = flash_stats(0, batch, heads, rows, index);
        Tensor& softmax_sum = flash_stats(1, batch, heads, rows, index);
        // query, key, value, realShift, dropMask, paddingMask, attenMask,
        // prefix, then the scale and the pattern.
        score.run(index, args.tensor(query), args.tensor(key), args.tensor(value),
                  AclTensorRef(), AclTensorRef(), AclTensorRef(),
                  flag.defined() ? args.tensor(flag) : AclTensorRef(), AclTensorRef(),
                  weight, 1.0, pre_tokens, next_tokens, heads, layout, inner_precise,
                  sparse_mode, args.tensor(softmax_max), args.tensor(softmax_sum),
                  AclTensorRef(), args.tensor(out));
        return out;
    }
    // The entry takes nine optional slots before the head count: the position
    // and quantisation companions, of which the two sequence lengths are
    // integer arrays rather than tensors.
    if (single) return std::nullopt;
    api.run(index, args.tensor(query), args.tensor(key), args.tensor(value),
            AclTensorRef(),                                        // pseShift
            flag.defined() ? args.tensor(flag) : AclTensorRef(),    // attenMask
            AclTensorRef(),                                        // actualSeqLengths
            AclTensorRef(),                                        // actualSeqLengthsKv
            AclTensorRef(),                                        // deqScale1
            AclTensorRef(),                                        // quantScale1
            AclTensorRef(),                                        // deqScale2
            AclTensorRef(),                                        // quantScale2
            AclTensorRef(),                                        // quantOffset2
            heads, weight, pre_tokens, next_tokens, layout, kv_heads,
            sparse_mode, inner_precise, args.tensor(out));
    return out;
}

Tensor sdpa_kernel(const Tensor& query, const Tensor& key, const Tensor& value,
                   const std::optional<Tensor>& attn_mask, double dropout_p, bool is_causal,
                   std::optional<double> scale, bool enable_gqa) {
    if (auto fused = sdpa_flash(query, key, value, attn_mask, dropout_p, is_causal, scale,
                                enable_gqa)) {
        return *fused;
    }
    if (!sdpa_native(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)) {
        return cpu_fallback::Kernel<"scaled_dot_product_attention",
                                    sig::scaled_dot_product_attention>::call(
            query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa);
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
    const double weight = scale.has_value() ? *scale : 1.0 / std::sqrt(static_cast<double>(head_dim));
    const double root = std::sqrt(std::abs(weight));
    Tensor attn = q.mul(Scalar(weight < 0.0 ? -root : root))
                      .matmul(k.transpose(-2, -1).mul(Scalar(root)));
    const double neg_inf = -std::numeric_limits<double>::infinity();
    if (is_causal) {
        const int64_t rows = query.sizes()[2];
        const int64_t cols = key.sizes()[2];
        Tensor lower = empty_on({rows, cols}, compute, index_of(query.device()));
        lower.fill_(Scalar(1.0));
        // A kept entry is one and its logarithm zero; a masked entry is zero
        // and its logarithm negative infinity.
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

// -- SiLU gating -------------------------------------------------------------

// silu(gate) * up.  The operands have to agree in shape and type, so a pair
// that does not is handed to the host, which raises the matching error.
Tensor silu_mul_kernel(const Tensor& gate, const Tensor& up) {
    auto host = [&]() { return cpu_fallback::Kernel<"silu_mul", sig::silu_mul>::call(gate, up); };
    if (!gate.device().is_privateuse1() || !up.device().is_privateuse1() ||
        gate.dtype() != up.dtype() || !is_native_float(gate.dtype()) ||
        gate.sizes().vec() != up.sizes().vec() || gate.numel() == 0) {
        return host();
    }
    const Tensor gated = gate.silu();
    const Tensor out = gated.mul(up);
    return out.device().is_privateuse1() ? out : host();
}

// The gated product under the swiglu spelling.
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

// The last axis packs the gate half followed by the up half.
Tensor silu_and_mul_kernel(const Tensor& input) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"silu_and_mul", sig::silu_and_mul>::call(input);
    };
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dim() == 0) {
        return host();
    }
    const int64_t axis = input.dim() - 1;
    const int64_t width = input.size(axis);
    if ((width & 1) != 0) return host();
    const int64_t half = width / 2;
    const Tensor gate = input.narrow(axis, 0, half);
    const Tensor up = input.narrow(axis, half, half);
    const Tensor out = gate.silu().mul(up);
    return out.device().is_privateuse1() ? out : host();
}

// -- SiLU gating backward ----------------------------------------------------

// The two branch gradients of silu(gate) * up: the gate receives
// grad * up * s * (1 + gate * (1 - s)) and the up branch grad * silu(gate),
// with s the sigmoid of the gate.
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

// The packed forward splits the last axis, so the gradient follows the same
// split and is written back as one packed operand.
Tensor silu_and_mul_backward_kernel(const Tensor& grad, const Tensor& input) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"silu_and_mul_backward",
                                    sig::silu_and_mul_backward>::call(grad, input);
    };
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dim() == 0 || grad.device() != input.device()) {
        return host();
    }
    const int64_t axis = input.dim() - 1;
    const int64_t width = input.size(axis);
    const int64_t half = width / 2;
    if (width != 2 * half || grad.dim() != input.dim()) return host();
    std::vector<int64_t> expect = input.sizes().vec();
    expect[static_cast<size_t>(axis)] = half;
    if (grad.sizes().vec() != expect) return host();
    const Tensor gate = input.narrow(axis, 0, half);
    const Tensor up = input.narrow(axis, half, half);
    auto r = silu_mul_grad(grad, gate, up);
    if (!r) return host();
    const Tensor out = Tensor::cat({std::get<0>(*r), std::get<1>(*r)}, axis);
    return out.device().is_privateuse1() ? out : host();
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
}

} // namespace npu
} // namespace tensorplay
