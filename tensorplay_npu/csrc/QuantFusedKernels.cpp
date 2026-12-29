// Frontier CANN 9.2 quantized, fused normalization, and MC2 compute-comm
// overlap operators:
//   - aclnnAddRmsNorm (fused residual add + RMSNorm)
//   - aclnnAddLayerNorm (fused residual add + LayerNorm)
//   - aclnnDynamicQuantV2 (per-token dynamic INT8 quantization)
//   - aclnnQuantMatmulV5 / aclnnQuantMatmulV4 (W8A8 quantized matmul)
//   - aclnnMatmulAllReduce (MC2 fused MatMul + HCCL AllReduce on Ascend A3)
//
// Exposed via a clean, zero-copy extern "C" ABI (taking raw NPU device pointers
// and contiguous/strided metadata) so Python frontends can allocate outputs via
// TensorPlay's caching allocator and dispatch directly onto the active stream
// with full ACLGraph capture compatibility.

#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "AscendOpApi.h"
#include "AscendRuntime.h"

namespace tensorplay {
namespace npu {

// Shared compressed [2048, 2048] upper-triangular causal Bool mask from FusionKernels.cpp.
const Tensor& causal_flag_mask(int index);

namespace {

thread_local std::string g_fused_error;

void set_fused_error(const std::string& msg) { g_fused_error = msg; }

// Compact dtype code shared with Python callers (matches distributed.py).
//   0: uint8, 1: int8, 2: int16, 3: int32, 4: int64,
//   5: float16, 6: float32, 7: bfloat16, 8: uint64, 9: bool,
//   10: float8_e4m3fn, 11: float8_e5m2
bool map_acl_dtype(int code, aclDataType* out, DType* tp_out = nullptr) {
    switch (code) {
        case 0: *out = ACL_UINT8; if (tp_out) *tp_out = DType::UInt8; return true;
        case 1: *out = ACL_INT8; if (tp_out) *tp_out = DType::Int8; return true;
        case 2: *out = ACL_INT16; if (tp_out) *tp_out = DType::Int16; return true;
        case 3: *out = ACL_INT32; if (tp_out) *tp_out = DType::Int32; return true;
        case 4: *out = ACL_INT64; if (tp_out) *tp_out = DType::Int64; return true;
        case 5: *out = ACL_FLOAT16; if (tp_out) *tp_out = DType::Float16; return true;
        case 6: *out = ACL_FLOAT; if (tp_out) *tp_out = DType::Float32; return true;
        case 7: *out = ACL_BF16; if (tp_out) *tp_out = DType::BFloat16; return true;
        case 8: *out = ACL_UINT64; if (tp_out) *tp_out = DType::UInt64; return true;
        case 9: *out = ACL_BOOL; if (tp_out) *tp_out = DType::Bool; return true;
        case 10:
            *out = static_cast<aclDataType>(36); // ACL_FLOAT8_E4M3FN
            if (tp_out) *tp_out = DType::Float8_e4m3fn;
            return true;
        case 11:
            *out = static_cast<aclDataType>(35); // ACL_FLOAT8_E5M2
            if (tp_out) *tp_out = DType::Float8_e5m2;
            return true;
        default: return false;
    }
}

// Owning wrapper around a raw aclTensor descriptor built directly from device
// pointer + shape + strides without constructing a TensorPlay Tensor.
struct RawAclTensor {
    AclTensorRef ref;

    bool init(void* ptr, const int64_t* shape, const int64_t* strides, int ndim,
              int dtype_code, aclFormat fmt = ACL_FORMAT_ND) {
        if (!ptr || ndim < 0 || ndim > kMaxAclDims) return false;
        aclDataType acl_dt = ACL_DT_UNDEFINED;
        DType tp_dt = DType::Float32;
        if (!map_acl_dtype(dtype_code, &acl_dt, &tp_dt)) return false;

        int64_t storage_len = 1;
        if (ndim > 0) {
            int64_t max_off = 0;
            for (int i = 0; i < ndim; ++i) {
                ref.sizes[i] = shape[i];
                ref.strides[i] = strides[i];
                if (shape[i] == 0) {
                    storage_len = 0;
                    break;
                }
                max_off += (shape[i] - 1) * strides[i];
            }
            if (storage_len != 0) storage_len = max_off + 1;
        }
        int64_t storage_dims[1] = {storage_len};
        aclTensor* raw = aclCreateTensor(
            ref.sizes, static_cast<uint64_t>(ndim), acl_dt,
            ref.strides, /*offset=*/0, fmt, storage_dims, 1, ptr);
        if (!raw) return false;
        ref.ptr = raw;
        ref.storage = ptr;
        ref.dtype = tp_dt;
        ref.storage_offset = 0;
        ref.storage_elems = storage_len;
        ref.ndim = ndim;
        ref.format = fmt;
        ref.keep = std::shared_ptr<void>(raw, [](void* p) {
            if (p) aclDestroyTensor(static_cast<aclTensor*>(p));
        });
        return true;
    }
};

} // namespace

extern "C" {

const char* tp_npu_fused_last_error() { return g_fused_error.c_str(); }

// -- Fused Add + RMSNorm (aclnnAddRmsNorm) -----------------------------------
int tp_npu_add_rms_norm(
    void* x1_ptr, const int64_t* x1_shape, const int64_t* x1_strides, int x1_ndim, int x_dtype,
    void* x2_ptr, const int64_t* x2_shape, const int64_t* x2_strides, int x2_ndim,
    void* gamma_ptr, const int64_t* gamma_shape, const int64_t* gamma_strides, int gamma_ndim,
    double epsilon,
    void* y_ptr, const int64_t* y_shape, const int64_t* y_strides, int y_ndim,
    void* rstd_ptr, const int64_t* rstd_shape, const int64_t* rstd_strides, int rstd_ndim,
    void* xout_ptr, const int64_t* xout_shape, const int64_t* xout_strides, int xout_ndim,
    int device) {
    try {
        static const OpApi api("aclnnAddRmsNorm");
        if (!api.valid()) {
            set_fused_error("aclnnAddRmsNorm is unavailable");
            return -1;
        }
        RawAclTensor x1, x2, g, y, rstd, xout;
        if (!x1.init(x1_ptr, x1_shape, x1_strides, x1_ndim, x_dtype) ||
            !x2.init(x2_ptr, x2_shape, x2_strides, x2_ndim, x_dtype) ||
            !g.init(gamma_ptr, gamma_shape, gamma_strides, gamma_ndim, x_dtype) ||
            !y.init(y_ptr, y_shape, y_strides, y_ndim, x_dtype) ||
            !rstd.init(rstd_ptr, rstd_shape, rstd_strides, rstd_ndim, /*float32=*/6) ||
            !xout.init(xout_ptr, xout_shape, xout_strides, xout_ndim, x_dtype)) {
            set_fused_error("tp_npu_add_rms_norm: invalid tensor descriptor");
            return -1;
        }
        api.run(device, x1.ref, x2.ref, g.ref, epsilon, y.ref, rstd.ref, xout.ref);
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- Fused Add + LayerNorm (aclnnAddLayerNorm) -------------------------------
int tp_npu_add_layer_norm(
    void* x1_ptr, const int64_t* x1_shape, const int64_t* x1_strides, int x1_ndim, int x_dtype,
    void* x2_ptr, const int64_t* x2_shape, const int64_t* x2_strides, int x2_ndim,
    void* gamma_ptr, const int64_t* gamma_shape, const int64_t* gamma_strides, int gamma_ndim,
    void* beta_ptr, const int64_t* beta_shape, const int64_t* beta_strides, int beta_ndim,
    double epsilon, int additional_output,
    void* y_ptr, const int64_t* y_shape, const int64_t* y_strides, int y_ndim,
    void* mean_ptr, const int64_t* mean_shape, const int64_t* mean_strides, int mean_ndim,
    void* rstd_ptr, const int64_t* rstd_shape, const int64_t* rstd_strides, int rstd_ndim,
    void* xout_ptr, const int64_t* xout_shape, const int64_t* xout_strides, int xout_ndim,
    int device) {
    try {
        static const OpApi api("aclnnAddLayerNorm");
        if (!api.valid()) {
            set_fused_error("aclnnAddLayerNorm is unavailable");
            return -1;
        }
        RawAclTensor x1, x2, g, b, y, mean, rstd, xout;
        if (!x1.init(x1_ptr, x1_shape, x1_strides, x1_ndim, x_dtype) ||
            !x2.init(x2_ptr, x2_shape, x2_strides, x2_ndim, x_dtype) ||
            !g.init(gamma_ptr, gamma_shape, gamma_strides, gamma_ndim, x_dtype) ||
            !b.init(beta_ptr, beta_shape, beta_strides, beta_ndim, x_dtype) ||
            !y.init(y_ptr, y_shape, y_strides, y_ndim, x_dtype) ||
            !mean.init(mean_ptr, mean_shape, mean_strides, mean_ndim, /*float32=*/6) ||
            !rstd.init(rstd_ptr, rstd_shape, rstd_strides, rstd_ndim, /*float32=*/6) ||
            !xout.init(xout_ptr, xout_shape, xout_strides, xout_ndim, x_dtype)) {
            set_fused_error("tp_npu_add_layer_norm: invalid tensor descriptor");
            return -1;
        }
        api.run(device, x1.ref, x2.ref, g.ref, b.ref, AclTensorRef(), epsilon,
                additional_output != 0, y.ref, mean.ref, rstd.ref, xout.ref);
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- Per-Token Dynamic Quantization (aclnnDynamicQuantV2 / aclnnDynamicQuant) -
// Quantizes float16/bfloat16 x [..., K] -> int8 y [..., K] + float32 scale [...].
int tp_npu_dynamic_quant(
    void* x_ptr, const int64_t* x_shape, const int64_t* x_strides, int x_ndim, int x_dtype,
    void* smooth_ptr, const int64_t* smooth_shape, const int64_t* smooth_strides, int smooth_ndim,
    void* y_ptr, const int64_t* y_shape, const int64_t* y_strides, int y_ndim, int dst_dtype_code,
    void* scale_ptr, const int64_t* scale_shape, const int64_t* scale_strides, int scale_ndim,
    void* offset_ptr, const int64_t* offset_shape, const int64_t* offset_strides, int offset_ndim,
    int device) {
    try {
        static const OpApi api_v2("aclnnDynamicQuantV2");
        static const OpApi api_v1("aclnnDynamicQuant");
        if (!api_v2.valid() && !api_v1.valid()) {
            set_fused_error("aclnnDynamicQuantV2/aclnnDynamicQuant unavailable");
            return -1;
        }
        RawAclTensor x, smooth, y, scale, offset;
        if (!x.init(x_ptr, x_shape, x_strides, x_ndim, x_dtype) ||
            !y.init(y_ptr, y_shape, y_strides, y_ndim, dst_dtype_code) ||
            !scale.init(scale_ptr, scale_shape, scale_strides, scale_ndim, /*float32=*/6)) {
            set_fused_error("tp_npu_dynamic_quant: invalid tensor descriptor");
            return -1;
        }
        if (smooth_ptr != nullptr &&
            !smooth.init(smooth_ptr, smooth_shape, smooth_strides, smooth_ndim, x_dtype)) {
            set_fused_error("tp_npu_dynamic_quant: invalid smooth_scales descriptor");
            return -1;
        }
        if (offset_ptr != nullptr &&
            !offset.init(offset_ptr, offset_shape, offset_strides, offset_ndim, /*float32=*/6)) {
            set_fused_error("tp_npu_dynamic_quant: invalid offset descriptor");
            return -1;
        }
        aclDataType dst_acl_dt = ACL_INT8;
        if (!map_acl_dtype(dst_dtype_code, &dst_acl_dt)) {
            set_fused_error("tp_npu_dynamic_quant: unsupported dst dtype");
            return -1;
        }
        if (api_v2.valid()) {
            api_v2.run(device,
                       x.ref,
                       smooth_ptr ? smooth.ref : AclTensorRef(),
                       AclTensorRef(), // groupIndexOptional
                       static_cast<int64_t>(dst_acl_dt),
                       y.ref,
                       scale.ref,
                       offset_ptr ? offset.ref : AclTensorRef());
        } else {
            api_v1.run(device,
                       x.ref,
                       smooth_ptr ? smooth.ref : AclTensorRef(),
                       y.ref,
                       scale.ref);
        }
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- Quantized Matmul (aclnnQuantMatmulV5 with aclnnQuantMatmulV4 fallback) --
// Computes dequantized W8A8 matrix product:
//   out = (x1 @ x2) * x1_scale * x2_scale + bias
// where x1, x2 are INT8, x2_scale is per-channel/per-tensor (float32/bf16/int64/uint64),
// optional x1_scale is per-token float32, optional bias is int32/bf16/fp16/fp32,
// and out is fp16/bf16/int32.
int tp_npu_quant_matmul(
    void* x1_ptr, const int64_t* x1_shape, const int64_t* x1_strides, int x1_ndim, int x1_dtype,
    void* x2_ptr, const int64_t* x2_shape, const int64_t* x2_strides, int x2_ndim, int x2_dtype,
    void* x2_scale_ptr, const int64_t* x2_scale_shape, const int64_t* x2_scale_strides,
    int x2_scale_ndim, int x2_scale_dtype,
    void* x1_scale_ptr, const int64_t* x1_scale_shape, const int64_t* x1_scale_strides,
    int x1_scale_ndim, int x1_scale_dtype,
    void* bias_ptr, const int64_t* bias_shape, const int64_t* bias_strides,
    int bias_ndim, int bias_dtype,
    int transpose_x1, int transpose_x2, int64_t group_size,
    void* out_ptr, const int64_t* out_shape, const int64_t* out_strides, int out_ndim,
    int out_dtype, int device) {
    try {
        static const OpApi api_v5("aclnnQuantMatmulV5");
        static const OpApi api_v4("aclnnQuantMatmulV4");
        if (!api_v5.valid() && !api_v4.valid()) {
            set_fused_error("aclnnQuantMatmulV5/V4 unavailable");
            return -1;
        }
        RawAclTensor x1, x2, x2_scale, x1_scale, bias, out;
        if (!x1.init(x1_ptr, x1_shape, x1_strides, x1_ndim, x1_dtype) ||
            !x2.init(x2_ptr, x2_shape, x2_strides, x2_ndim, x2_dtype) ||
            !x2_scale.init(x2_scale_ptr, x2_scale_shape, x2_scale_strides, x2_scale_ndim,
                           x2_scale_dtype) ||
            !out.init(out_ptr, out_shape, out_strides, out_ndim, out_dtype)) {
            set_fused_error("tp_npu_quant_matmul: invalid tensor descriptor");
            return -1;
        }
        if (x1_scale_ptr != nullptr &&
            !x1_scale.init(x1_scale_ptr, x1_scale_shape, x1_scale_strides, x1_scale_ndim,
                           x1_scale_dtype)) {
            set_fused_error("tp_npu_quant_matmul: invalid x1_scale descriptor");
            return -1;
        }
        if (bias_ptr != nullptr &&
            !bias.init(bias_ptr, bias_shape, bias_strides, bias_ndim, bias_dtype)) {
            set_fused_error("tp_npu_quant_matmul: invalid bias descriptor");
            return -1;
        }
        if (api_v5.valid()) {
            api_v5.run(device,
                       x1.ref,
                       x2.ref,
                       x1_scale_ptr ? x1_scale.ref : AclTensorRef(), // x1Scale
                       x2_scale.ref,                                  // x2Scale
                       AclTensorRef(),                                // yScale
                       AclTensorRef(),                                // x1Offset
                       AclTensorRef(),                                // x2Offset
                       AclTensorRef(),                                // yOffset
                       bias_ptr ? bias.ref : AclTensorRef(),          // bias
                       transpose_x1 != 0,
                       transpose_x2 != 0,
                       group_size,
                       out.ref);
        } else {
            api_v4.run(device,
                       x1.ref,
                       x2.ref,
                       x2_scale.ref,                                  // scale
                       AclTensorRef(),                                // offset
                       x1_scale_ptr ? x1_scale.ref : AclTensorRef(), // pertokenScaleOptional
                       bias_ptr ? bias.ref : AclTensorRef(),          // bias
                       transpose_x1 != 0,
                       transpose_x2 != 0,
                       out.ref);
        }
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- MC2 Fused Matmul + AllReduce (aclnnMatmulAllReduce) ---------------------
// Overlaps Ascend Cube MatMul tiles with HCCS AllReduce across chips in a
// single CANN 9.2 MC2 kernel (supports float16 and bfloat16).
int tp_npu_matmul_all_reduce_available() {
    static const OpApi api("aclnnMatmulAllReduce");
    return api.valid() ? 1 : 0;
}

int tp_npu_matmul_all_reduce(
    void* x1_ptr, const int64_t* x1_shape, const int64_t* x1_strides, int x1_ndim, int dtype_code,
    void* x2_ptr, const int64_t* x2_shape, const int64_t* x2_strides, int x2_ndim,
    void* bias_ptr, const int64_t* bias_shape, const int64_t* bias_strides, int bias_ndim,
    void* out_ptr, const int64_t* out_shape, const int64_t* out_strides, int out_ndim,
    const char* group_name, const char* reduce_op, int64_t comm_turn, int64_t stream_mode,
    int device) {
    try {
        static const OpApi api("aclnnMatmulAllReduce");
        if (!api.valid()) {
            set_fused_error("aclnnMatmulAllReduce is unavailable");
            return -1;
        }
        if (!group_name || *group_name == '\0') {
            set_fused_error("tp_npu_matmul_all_reduce: empty HCCL group name");
            return -1;
        }
        RawAclTensor x1, x2, bias, out;
        if (!x1.init(x1_ptr, x1_shape, x1_strides, x1_ndim, dtype_code) ||
            !x2.init(x2_ptr, x2_shape, x2_strides, x2_ndim, dtype_code) ||
            !out.init(out_ptr, out_shape, out_strides, out_ndim, dtype_code)) {
            set_fused_error("tp_npu_matmul_all_reduce: invalid tensor descriptor");
            return -1;
        }
        if (bias_ptr != nullptr &&
            !bias.init(bias_ptr, bias_shape, bias_strides, bias_ndim, dtype_code)) {
            set_fused_error("tp_npu_matmul_all_reduce: invalid bias descriptor");
            return -1;
        }
        const char* op_str = (reduce_op && *reduce_op != '\0') ? reduce_op : "sum";
        api.run(device,
                x1.ref,
                x2.ref,
                bias_ptr ? bias.ref : AclTensorRef(),
                group_name,
                op_str,
                comm_turn,
                stream_mode,
                out.ref);
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- MC2 Fused Matmul + ReduceScatter (aclnnMatmulReduceScatter) -------------
// Native Ascend A3 (ascend910_93) MC2 kernel for Sequence Parallelism / TP.
int tp_npu_matmul_reduce_scatter_available() {
    static const OpApi api("aclnnMatmulReduceScatter");
    return api.valid() ? 1 : 0;
}

int tp_npu_matmul_reduce_scatter(
    void* x1_ptr, const int64_t* x1_shape, const int64_t* x1_strides, int x1_ndim, int dtype_code,
    void* x2_ptr, const int64_t* x2_shape, const int64_t* x2_strides, int x2_ndim,
    void* bias_ptr, const int64_t* bias_shape, const int64_t* bias_strides, int bias_ndim,
    void* out_ptr, const int64_t* out_shape, const int64_t* out_strides, int out_ndim,
    const char* group_name, const char* reduce_op, int64_t comm_turn, int64_t stream_mode,
    int device) {
    try {
        static const OpApi api("aclnnMatmulReduceScatter");
        if (!api.valid()) {
            set_fused_error("aclnnMatmulReduceScatter is unavailable");
            return -1;
        }
        if (!group_name || *group_name == '\0') {
            set_fused_error("tp_npu_matmul_reduce_scatter: empty HCCL group name");
            return -1;
        }
        RawAclTensor x1, x2, bias, out;
        if (!x1.init(x1_ptr, x1_shape, x1_strides, x1_ndim, dtype_code) ||
            !x2.init(x2_ptr, x2_shape, x2_strides, x2_ndim, dtype_code) ||
            !out.init(out_ptr, out_shape, out_strides, out_ndim, dtype_code)) {
            set_fused_error("tp_npu_matmul_reduce_scatter: invalid tensor descriptor");
            return -1;
        }
        if (bias_ptr != nullptr &&
            !bias.init(bias_ptr, bias_shape, bias_strides, bias_ndim, dtype_code)) {
            set_fused_error("tp_npu_matmul_reduce_scatter: invalid bias descriptor");
            return -1;
        }
        const char* op_str = (reduce_op && *reduce_op != '\0') ? reduce_op : "sum";
        api.run(device,
                x1.ref,
                x2.ref,
                bias_ptr ? bias.ref : AclTensorRef(),
                group_name,
                op_str,
                comm_turn,
                stream_mode,
                out.ref);
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- MC2 Fused AllGather + Matmul (aclnnAllGatherMatmul) ---------------------
// Native Ascend A3 (ascend910_93) MC2 kernel for Sequence Parallelism / TP.
int tp_npu_all_gather_matmul_available() {
    static const OpApi api("aclnnAllGatherMatmul");
    return api.valid() ? 1 : 0;
}

int tp_npu_all_gather_matmul(
    void* x1_ptr, const int64_t* x1_shape, const int64_t* x1_strides, int x1_ndim, int dtype_code,
    void* x2_ptr, const int64_t* x2_shape, const int64_t* x2_strides, int x2_ndim,
    void* bias_ptr, const int64_t* bias_shape, const int64_t* bias_strides, int bias_ndim,
    void* out_ptr, const int64_t* out_shape, const int64_t* out_strides, int out_ndim,
    void* gather_out_ptr, const int64_t* gather_shape, const int64_t* gather_strides, int gather_ndim,
    const char* group_name, int64_t gather_index, int64_t comm_turn, int64_t stream_mode,
    int device) {
    try {
        static const OpApi api("aclnnAllGatherMatmul");
        if (!api.valid()) {
            set_fused_error("aclnnAllGatherMatmul is unavailable");
            return -1;
        }
        if (!group_name || *group_name == '\0') {
            set_fused_error("tp_npu_all_gather_matmul: empty HCCL group name");
            return -1;
        }
        RawAclTensor x1, x2, bias, out, gather_out;
        if (!x1.init(x1_ptr, x1_shape, x1_strides, x1_ndim, dtype_code) ||
            !x2.init(x2_ptr, x2_shape, x2_strides, x2_ndim, dtype_code) ||
            !out.init(out_ptr, out_shape, out_strides, out_ndim, dtype_code)) {
            set_fused_error("tp_npu_all_gather_matmul: invalid tensor descriptor");
            return -1;
        }
        if (bias_ptr != nullptr &&
            !bias.init(bias_ptr, bias_shape, bias_strides, bias_ndim, dtype_code)) {
            set_fused_error("tp_npu_all_gather_matmul: invalid bias descriptor");
            return -1;
        }
        if (gather_out_ptr != nullptr &&
            !gather_out.init(gather_out_ptr, gather_shape, gather_strides, gather_ndim, dtype_code)) {
            set_fused_error("tp_npu_all_gather_matmul: invalid gather_out descriptor");
            return -1;
        }
        api.run(device,
                x1.ref,
                x2.ref,
                bias_ptr ? bias.ref : AclTensorRef(),
                group_name,
                gather_index,
                comm_turn,
                stream_mode,
                out.ref,
                gather_out_ptr ? gather_out.ref : AclTensorRef());
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- Native Paged Attention (aclnnFusedInferAttentionScoreV5) ----------------
// Single-kernel CANN 9.2 paged attention with native blockTable, blockSize,
// actualSeqLengthsKv, and GQA (numKeyValueHeads).
int tp_npu_paged_attention_fia_v5_available() {
    static const OpApi api("aclnnFusedInferAttentionScoreV5");
    return api.valid() ? 1 : 0;
}

int tp_npu_paged_attention_fia_v5(
    void* q_ptr, const int64_t* q_shape, const int64_t* q_strides, int q_ndim, int dtype_code,
    void* kc_ptr, const int64_t* kc_shape, const int64_t* kc_strides, int kc_ndim,
    void* vc_ptr, const int64_t* vc_shape, const int64_t* vc_strides, int vc_ndim,
    void* bt_ptr, const int64_t* bt_shape, const int64_t* bt_strides, int bt_ndim,
    const int64_t* actual_seq_kv, int actual_seq_kv_len,
    const int64_t* actual_seq_q, int actual_seq_q_len,
    int64_t num_heads, int64_t num_kv_heads, double scale_value,
    int64_t block_size, int64_t sparse_mode, int64_t pre_tokens, int64_t next_tokens,
    int64_t inner_precise, const char* input_layout,
    void* out_ptr, const int64_t* out_shape, const int64_t* out_strides, int out_ndim,
    int device) {
    try {
        static const OpApi api("aclnnFusedInferAttentionScoreV5");
        if (!api.valid()) {
            set_fused_error("aclnnFusedInferAttentionScoreV5 is unavailable");
            return -1;
        }
        struct SingleListState {
            AclTensorRef item;
            aclTensorList* list = nullptr;
            ~SingleListState() {
                // aclDestroyTensorList destroys both the list and its element tensors.
                if (list) aclDestroyTensorList(list);
            }
        };
        auto make_single_list = [&](void* ptr, const int64_t* shape, const int64_t* strides,
                                    int ndim, std::shared_ptr<SingleListState>* out_state,
                                    AclTensorListRef* out_ref) -> bool {
            if (!ptr || ndim < 0 || ndim > kMaxAclDims) return false;
            aclDataType acl_dt = ACL_DT_UNDEFINED;
            DType tp_dt = DType::Float32;
            if (!map_acl_dtype(dtype_code, &acl_dt, &tp_dt)) return false;
            auto st = std::make_shared<SingleListState>();
            int64_t storage_len = 1;
            if (ndim > 0) {
                int64_t max_off = 0;
                for (int i = 0; i < ndim; ++i) {
                    st->item.sizes[i] = shape[i];
                    st->item.strides[i] = strides[i];
                    if (shape[i] == 0) {
                        storage_len = 0;
                        break;
                    }
                    max_off += (shape[i] - 1) * strides[i];
                }
                if (storage_len != 0) storage_len = max_off + 1;
            }
            int64_t storage_dims[1] = {storage_len};
            aclTensor* raw = aclCreateTensor(
                st->item.sizes, static_cast<uint64_t>(ndim), acl_dt,
                st->item.strides, /*offset=*/0, ACL_FORMAT_ND, storage_dims, 1, ptr);
            if (!raw) return false;
            st->item.ptr = raw;
            st->item.storage = ptr;
            st->item.dtype = tp_dt;
            st->item.storage_offset = 0;
            st->item.storage_elems = storage_len;
            st->item.ndim = ndim;
            st->item.format = ACL_FORMAT_ND;
            aclTensor* arr[1] = {raw};
            st->list = aclCreateTensorList(arr, 1);
            if (!st->list) {
                aclDestroyTensor(raw);
                return false;
            }
            out_ref->ptr = st->list;
            out_ref->tensors = &st->item;
            out_ref->size = 1;
            out_ref->owner = nullptr;
            *out_state = std::move(st);
            return true;
        };

        RawAclTensor q, bt, out;
        std::shared_ptr<SingleListState> k_state, v_state;
        AclTensorListRef k_list, v_list;
        if (!q.init(q_ptr, q_shape, q_strides, q_ndim, dtype_code) ||
            !make_single_list(kc_ptr, kc_shape, kc_strides, kc_ndim, &k_state, &k_list) ||
            !make_single_list(vc_ptr, vc_shape, vc_strides, vc_ndim, &v_state, &v_list) ||
            !bt.init(bt_ptr, bt_shape, bt_strides, bt_ndim, /*int32=*/3) ||
            !out.init(out_ptr, out_shape, out_strides, out_ndim, dtype_code)) {
            set_fused_error("tp_npu_paged_attention_fia_v5: invalid tensor descriptor");
            return -1;
        }
        // Keep key/value list states alive for the duration of async Phase 2 via q.ref.keep.
        auto keep_bundle = std::make_shared<std::tuple<
            std::shared_ptr<void>, std::shared_ptr<SingleListState>,
            std::shared_ptr<SingleListState>>>(q.ref.keep, k_state, v_state);
        q.ref.keep = std::move(keep_bundle);

        AclArgs args;
        AclIntArrayRef seq_q_ref;
        if (actual_seq_q != nullptr && actual_seq_q_len > 0) {
            std::vector<int64_t> sq(actual_seq_q, actual_seq_q + actual_seq_q_len);
            seq_q_ref = args.ints(sq);
        }
        AclIntArrayRef seq_kv_ref;
        if (actual_seq_kv != nullptr && actual_seq_kv_len > 0) {
            std::vector<int64_t> skv(actual_seq_kv, actual_seq_kv + actual_seq_kv_len);
            seq_kv_ref = args.ints(skv);
        }
        AclTensorRef mask_ref;
        if (sparse_mode == 2 || sparse_mode == 3) {
            mask_ref = args.tensor(causal_flag_mask(device));
        }
        static char layout_bnsd[] = "BNSD";
        static char layout_bsnd[] = "BSND";
        static char layout_tnd[] = "TND";
        char* layout_ptr = layout_bnsd;
        if (input_layout != nullptr) {
            if (std::strcmp(input_layout, "BSND") == 0) {
                layout_ptr = layout_bsnd;
            } else if (std::strcmp(input_layout, "TND") == 0) {
                layout_ptr = layout_tnd;
            }
        }

        api.run(device,
                q.ref,
                k_list,
                v_list,
                AclTensorRef(),                                // pseShiftOptional
                mask_ref,                                      // attenMaskOptional
                seq_q_ref,                                     // actualSeqLengthsOptional
                seq_kv_ref,                                    // actualSeqLengthsKvOptional
                AclTensorRef(), AclTensorRef(), AclTensorRef(),// deqScale1, quantScale1, deqScale2
                AclTensorRef(), AclTensorRef(),                // quantScale2, quantOffset2
                AclTensorRef(), AclTensorRef(),                // antiquantScale, antiquantOffset
                bt.ref,                                        // blockTableOptional
                AclTensorRef(), AclTensorRef(),                // queryPaddingSize, kvPaddingSize
                AclTensorRef(), AclTensorRef(),                // keyAntiquantScale/Offset
                AclTensorRef(), AclTensorRef(),                // valueAntiquantScale/Offset
                AclTensorRef(), AclTensorRef(),                // keySharedPrefix, valueSharedPrefix
                AclIntArrayRef(),                              // actualSharedPrefixLenOptional
                AclTensorRef(), AclTensorRef(), AclTensorRef(),// queryRope, keyRope, keyRopeAntiquantScale
                AclTensorRef(), AclTensorRef(),                // dequantScaleQuery, learnableSink
                AclIntArrayRef(), AclIntArrayRef(),            // qStartIdx, kvStartIdx
                num_heads,
                scale_value,
                pre_tokens,
                next_tokens,
                layout_ptr,
                num_kv_heads,
                sparse_mode,
                inner_precise,
                block_size,
                static_cast<int64_t>(0),                       // antiquantMode
                false,                                         // softmaxLseFlag
                static_cast<int64_t>(0),                       // keyAntiquantMode
                static_cast<int64_t>(0),                       // valueAntiquantMode
                static_cast<int64_t>(0),                       // queryQuantMode
                static_cast<int64_t>(0),                       // pseType
                out.ref,
                AclTensorRef());                               // softmaxLse
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- Native Packed Variable-Length FlashAttention (aclnnFlashAttentionVarLenScore)
// Executes TND packed variable-length attention in a single CANN 9.2 kernel
// with native GQA and compressed causal sparsity.
int tp_npu_varlen_flash_attn_available() {
    static const OpApi api("aclnnFlashAttentionVarLenScore");
    return api.valid() ? 1 : 0;
}

int tp_npu_varlen_flash_attn(
    void* q_ptr, const int64_t* q_shape, const int64_t* q_strides, int q_ndim, int dtype_code,
    void* k_ptr, const int64_t* k_shape, const int64_t* k_strides, int k_ndim,
    void* v_ptr, const int64_t* v_shape, const int64_t* v_strides, int v_ndim,
    const int64_t* actual_seq_q, int actual_seq_q_len,
    const int64_t* actual_seq_kv, int actual_seq_kv_len,
    int64_t num_heads, double scale_value,
    int64_t sparse_mode, int64_t pre_tokens, int64_t next_tokens, int64_t inner_precise,
    void* smax_ptr, const int64_t* smax_shape, const int64_t* smax_strides, int smax_ndim,
    void* ssum_ptr, const int64_t* ssum_shape, const int64_t* ssum_strides, int ssum_ndim,
    void* out_ptr, const int64_t* out_shape, const int64_t* out_strides, int out_ndim,
    int device) {
    try {
        static const OpApi api("aclnnFlashAttentionVarLenScore");
        if (!api.valid()) {
            set_fused_error("aclnnFlashAttentionVarLenScore is unavailable");
            return -1;
        }
        RawAclTensor q, k, v, smax, ssum, out;
        if (!q.init(q_ptr, q_shape, q_strides, q_ndim, dtype_code) ||
            !k.init(k_ptr, k_shape, k_strides, k_ndim, dtype_code) ||
            !v.init(v_ptr, v_shape, v_strides, v_ndim, dtype_code) ||
            !smax.init(smax_ptr, smax_shape, smax_strides, smax_ndim, /*float32=*/6) ||
            !ssum.init(ssum_ptr, ssum_shape, ssum_strides, ssum_ndim, /*float32=*/6) ||
            !out.init(out_ptr, out_shape, out_strides, out_ndim, dtype_code)) {
            set_fused_error("tp_npu_varlen_flash_attn: invalid tensor descriptor");
            return -1;
        }
        AclArgs args;
        std::vector<int64_t> sq(actual_seq_q, actual_seq_q + actual_seq_q_len);
        std::vector<int64_t> skv(actual_seq_kv, actual_seq_kv + actual_seq_kv_len);
        AclTensorRef mask_ref;
        if (sparse_mode == 2 || sparse_mode == 3) {
            mask_ref = args.tensor(causal_flag_mask(device));
        }
        static char layout_tnd[] = "TND";
        api.run(device,
                q.ref,
                k.ref,
                v.ref,
                AclTensorRef(),                  // realShiftOptional
                AclTensorRef(),                  // dropMaskOptional
                AclTensorRef(),                  // paddingMaskOptional
                mask_ref,                        // attenMaskOptional
                AclIntArrayRef(),                // prefixOptional
                args.ints(sq),                   // actualSeqQLenOptional
                args.ints(skv),                  // actualSeqKvLenOptional
                scale_value,
                1.0,                             // keepProb
                pre_tokens,
                next_tokens,
                num_heads,
                layout_tnd,
                inner_precise,
                sparse_mode,
                smax.ref,
                ssum.ref,
                AclTensorRef(),                  // softmaxOutOut
                out.ref);
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- Native Single-Kernel Cross Entropy Loss (aclnnCrossEntropyLoss) ---------
int tp_npu_cross_entropy_loss_available() {
    static const OpApi api("aclnnCrossEntropyLoss");
    return api.valid() ? 1 : 0;
}

int tp_npu_cross_entropy_loss(
    void* input_ptr, const int64_t* input_shape, const int64_t* input_strides, int input_ndim,
    int input_dtype,
    void* target_ptr, const int64_t* target_shape, const int64_t* target_strides, int target_ndim,
    int target_dtype,
    void* weight_ptr, const int64_t* weight_shape, const int64_t* weight_strides, int weight_ndim,
    int weight_dtype,
    const char* reduction, int64_t ignore_index, double label_smoothing,
    void* loss_ptr, const int64_t* loss_shape, const int64_t* loss_strides, int loss_ndim,
    int loss_dtype,
    void* log_prob_ptr, const int64_t* log_prob_shape, const int64_t* log_prob_strides,
    int log_prob_ndim, int log_prob_dtype,
    void* zloss_ptr, const int64_t* zloss_shape, const int64_t* zloss_strides, int zloss_ndim,
    void* lse_ptr, const int64_t* lse_shape, const int64_t* lse_strides, int lse_ndim,
    int device) {
    try {
        static const OpApi api("aclnnCrossEntropyLoss");
        if (!api.valid()) {
            set_fused_error("aclnnCrossEntropyLoss is unavailable");
            return -1;
        }
        RawAclTensor x, target, weight, loss, log_prob, zloss, lse;
        if (!x.init(input_ptr, input_shape, input_strides, input_ndim, input_dtype) ||
            !target.init(target_ptr, target_shape, target_strides, target_ndim, target_dtype) ||
            !loss.init(loss_ptr, loss_shape, loss_strides, loss_ndim, loss_dtype) ||
            !log_prob.init(log_prob_ptr, log_prob_shape, log_prob_strides, log_prob_ndim,
                           log_prob_dtype) ||
            !zloss.init(zloss_ptr, zloss_shape, zloss_strides, zloss_ndim, loss_dtype) ||
            !lse.init(lse_ptr, lse_shape, lse_strides, lse_ndim, loss_dtype)) {
            set_fused_error("tp_npu_cross_entropy_loss: invalid tensor descriptor");
            return -1;
        }
        if (weight_ptr != nullptr &&
            !weight.init(weight_ptr, weight_shape, weight_strides, weight_ndim, weight_dtype)) {
            set_fused_error("tp_npu_cross_entropy_loss: invalid weight descriptor");
            return -1;
        }
        static char red_mean[] = "mean";
        static char red_sum[] = "sum";
        static char red_none[] = "none";
        char* red_ptr = red_mean;
        if (reduction != nullptr) {
            if (std::strcmp(reduction, "sum") == 0) {
                red_ptr = red_sum;
            } else if (std::strcmp(reduction, "none") == 0) {
                red_ptr = red_none;
            }
        }
        api.run(device,
                x.ref,
                target.ref,
                weight_ptr ? weight.ref : AclTensorRef(),
                red_ptr,
                ignore_index,
                label_smoothing,
                0.0,    // lseSquareScaleForZloss
                false,  // returnZloss
                loss.ref,
                log_prob.ref,
                zloss.ref,
                lse.ref);
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

// -- Native Ascend C++ Gated DeltaNet Inter-Chunk Scan (Forward & Backward) --
// All inputs/outputs are chunk-major contiguous [NC, BH, ...] so every chunk
// slice is contiguous [BH, ...] with 100% CANN executor cache reuse and zero
// per-chunk Python loop overhead.  Recurrent states stay in Float32 while
// matrix multiplications run natively in mat_dtype (BF16/FP16/FP32) with fused
// 2*C batched matmuls ([kc; qs] @ state in fwd; [go; gvn] @ state^T and
// [qs^T, -kc^T] @ [go; gvn] in bwd) to maximize Ascend A3 Cube utilization.
int tp_npu_gdn_chunk_scan_fwd(
    void* value_ptr, void* kc_qs_ptr, void* attn_ptr,
    void* last_exp_ptr, void* kd_ptr,
    void* states_hist_ptr, void* v_new_ptr, void* out_ptr,
    void* st_lo_ptr, void* both_ptr, void* tmp_s_lo_ptr, void* tmp_s_f32_ptr,
    int64_t nc, int64_t bh, int64_t c_len, int64_t dk, int64_t dv,
    int mat_dtype_code, int device) {
    try {
        static const OpApi bmm_api("aclnnBatchMatMul");
        static const OpApi baddbmm_api("aclnnBaddbmm");
        static const OpApi sub_api("aclnnSub");
        static const OpApi copy_api("aclnnInplaceCopy");
        static const OpApi cast_api("aclnnCast");
        static const OpApi mul_api("aclnnMul");
        static const OpApi iadd_api("aclnnInplaceAdd");
        if (!bmm_api.valid() || !baddbmm_api.valid() || !sub_api.valid() ||
            !copy_api.valid() || !cast_api.valid() || !mul_api.valid() ||
            !iadd_api.valid()) {
            set_fused_error("tp_npu_gdn_chunk_scan_fwd: required aclnn ops unavailable");
            return -1;
        }
        aclDataType mat_acl_dt = ACL_DT_UNDEFINED;
        DType mat_tp_dt = DType::Float32;
        if (!map_acl_dtype(mat_dtype_code, &mat_acl_dt, &mat_tp_dt)) {
            set_fused_error("tp_npu_gdn_chunk_scan_fwd: unsupported mat dtype");
            return -1;
        }
        const bool low_prec = (mat_tp_dt != DType::Float32);
        const size_t elem_sz = low_prec ? 2u : 4u;
        const int64_t two_c = 2 * c_len;
        const size_t chunk_cdv_bytes = static_cast<size_t>(bh * c_len * dv) * elem_sz;
        const size_t chunk_2cdk_bytes = static_cast<size_t>(bh * two_c * dk) * elem_sz;
        const size_t chunk_dkc_bytes = static_cast<size_t>(bh * dk * c_len) * elem_sz;
        const size_t chunk_le_bytes = static_cast<size_t>(bh) * 4u;
        const size_t state_bytes = static_cast<size_t>(bh * dk * dv) * 4u;

        const int64_t sh_cdv[3] = {bh, c_len, dv};
        const int64_t st_cdv[3] = {c_len * dv, dv, 1};
        const int64_t sh_2cdk[3] = {bh, two_c, dk};
        const int64_t st_2cdk[3] = {two_c * dk, dk, 1};
        const int64_t sh_2cdv[3] = {bh, two_c, dv};
        const int64_t st_2cdv[3] = {two_c * dv, dv, 1};
        const int64_t sh_dkc[3] = {bh, dk, c_len};
        const int64_t st_dkc[3] = {dk * c_len, c_len, 1};
        const int64_t sh_dd[3] = {bh, dk, dv};
        const int64_t st_dd[3] = {dk * dv, dv, 1};
        const int64_t sh_le[3] = {bh, 1, 1};
        const int64_t st_le[3] = {1, 1, 1};

        constexpr int kF32 = 6;
        constexpr int8_t kCubeMath = 0;

        RawAclTensor st_lo_t, both_t, both_top_t, both_bot_t, tmp_lo_t, tmp_f32_t;
        char* both_base = static_cast<char*>(both_ptr);
        const size_t half_row_bytes = static_cast<size_t>(c_len * dv) * elem_sz;
        if (!both_t.init(both_base, sh_2cdv, st_2cdv, 3, mat_dtype_code) ||
            !both_top_t.init(both_base, sh_cdv, st_2cdv, 3, mat_dtype_code) ||
            !both_bot_t.init(both_base + half_row_bytes, sh_cdv, st_2cdv, 3, mat_dtype_code)) {
            set_fused_error("tp_npu_gdn_chunk_scan_fwd: invalid both scratch descriptor");
            return -1;
        }
        if (low_prec) {
            if (!st_lo_t.init(st_lo_ptr, sh_dd, st_dd, 3, mat_dtype_code) ||
                !tmp_lo_t.init(tmp_s_lo_ptr, sh_dd, st_dd, 3, mat_dtype_code) ||
                !tmp_f32_t.init(tmp_s_f32_ptr, sh_dd, st_dd, 3, kF32)) {
                set_fused_error("tp_npu_gdn_chunk_scan_fwd: invalid scratch descriptor");
                return -1;
            }
        }

        AclArgs sargs;
        const AclScalarRef beta_one_m = sargs.scalar(Scalar(1.0), mat_tp_dt);
        const AclScalarRef alpha_one_m = sargs.scalar(Scalar(1.0), mat_tp_dt);
        const AclScalarRef alpha_one_f = sargs.scalar(Scalar(1.0), DType::Float32);

        char* val_base = static_cast<char*>(value_ptr);
        char* kcqs_base = static_cast<char*>(kc_qs_ptr);
        char* le_base = static_cast<char*>(last_exp_ptr);
        char* kd_base = static_cast<char*>(kd_ptr);
        char* sh_base = static_cast<char*>(states_hist_ptr);
        char* vn_base = static_cast<char*>(v_new_ptr);
        char* out_base = static_cast<char*>(out_ptr);

        for (int64_t c = 0; c < nc; ++c) {
            RawAclTensor val_c, kcqs_c, le_c, kd_c, st_cur, st_nxt, vn_c, out_c;
            if (!val_c.init(val_base + c * chunk_cdv_bytes, sh_cdv, st_cdv, 3, mat_dtype_code) ||
                !kcqs_c.init(kcqs_base + c * chunk_2cdk_bytes, sh_2cdk, st_2cdk, 3, mat_dtype_code) ||
                !le_c.init(le_base + c * chunk_le_bytes, sh_le, st_le, 3, kF32) ||
                !kd_c.init(kd_base + c * chunk_dkc_bytes, sh_dkc, st_dkc, 3, mat_dtype_code) ||
                !st_cur.init(sh_base + c * state_bytes, sh_dd, st_dd, 3, kF32) ||
                !st_nxt.init(sh_base + (c + 1) * state_bytes, sh_dd, st_dd, 3, kF32) ||
                !vn_c.init(vn_base + c * chunk_cdv_bytes, sh_cdv, st_cdv, 3, mat_dtype_code) ||
                !out_c.init(out_base + c * chunk_cdv_bytes, sh_cdv, st_cdv, 3, mat_dtype_code)) {
                set_fused_error("tp_npu_gdn_chunk_scan_fwd: invalid chunk descriptor");
                return -1;
            }
            if (low_prec) {
                cast_api.run(device, st_cur.ref, mat_acl_dt, st_lo_t.ref);
            }
            const AclTensorRef& st_gemm = low_prec ? st_lo_t.ref : st_cur.ref;
            // Fused 2*C projection: [kc[c]; qs[c]] @ state[c] in one Cube BMM.
            bmm_api.run(device, kcqs_c.ref, st_gemm, both_t.ref, kCubeMath);
            // v_new[c] = value[c] - kc[c] @ state[c]
            sub_api.run(device, val_c.ref, both_top_t.ref, alpha_one_m, vn_c.ref);
            // out[c] = qs[c] @ state[c]
            copy_api.run(device, out_c.ref, both_bot_t.ref);
            // state[c+1] (FP32) = state[c] * last_exp[c] + k_decay_t[c] @ v_new[c]
            mul_api.run(device, st_cur.ref, le_c.ref, st_nxt.ref);
            if (low_prec) {
                bmm_api.run(device, kd_c.ref, vn_c.ref, tmp_lo_t.ref, kCubeMath);
                cast_api.run(device, tmp_lo_t.ref, ACL_FLOAT, tmp_f32_t.ref);
                iadd_api.run(device, st_nxt.ref, tmp_f32_t.ref, alpha_one_f);
            } else {
                baddbmm_api.run(device, st_nxt.ref, kd_c.ref, vn_c.ref,
                                alpha_one_f, alpha_one_f, st_nxt.ref, kCubeMath);
            }
        }

        // Hoisted intra-chunk contribution across all NC * BH chunks in 1 GEMM:
        // out += attn_all @ v_new_all
        const int64_t total_chunks = nc * bh;
        const int64_t sh_att_all[3] = {total_chunks, c_len, c_len};
        const int64_t st_att_all[3] = {c_len * c_len, c_len, 1};
        const int64_t sh_cdv_all[3] = {total_chunks, c_len, dv};
        const int64_t st_cdv_all[3] = {c_len * dv, dv, 1};
        RawAclTensor att_all_t, vn_all_t, out_all_t;
        if (!att_all_t.init(attn_ptr, sh_att_all, st_att_all, 3, mat_dtype_code) ||
            !vn_all_t.init(v_new_ptr, sh_cdv_all, st_cdv_all, 3, mat_dtype_code) ||
            !out_all_t.init(out_ptr, sh_cdv_all, st_cdv_all, 3, mat_dtype_code)) {
            set_fused_error("tp_npu_gdn_chunk_scan_fwd: invalid hoisted descriptor");
            return -1;
        }
        baddbmm_api.run(device, out_all_t.ref, att_all_t.ref, vn_all_t.ref,
                        beta_one_m, alpha_one_m, out_all_t.ref, kCubeMath);
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

int tp_npu_gdn_chunk_scan_bwd(
    void* grad_out_ptr, void* qs_nkc_ptr, void* attn_ptr,
    void* last_exp_ptr, void* kd_ptr, void* states_hist_ptr, void* v_new_ptr,
    void* d_state_ptr,
    void* grad_attn_ptr, void* grad_v_new_ptr, void* grad_qs_kc_ptr,
    void* grad_le_ptr, void* grad_kd_ptr,
    void* st_lo_ptr, void* dst_lo_ptr, void* go_gvn_ptr,
    void* tmp_s_lo_ptr, void* tmp_s_f32_ptr,
    int64_t nc, int64_t bh, int64_t c_len, int64_t dk, int64_t dv,
    int mat_dtype_code, int device) {
    try {
        static const OpApi bmm_api("aclnnBatchMatMul");
        static const OpApi baddbmm_api("aclnnBaddbmm");
        static const OpApi copy_api("aclnnInplaceCopy");
        static const OpApi cast_api("aclnnCast");
        static const OpApi mul_api("aclnnMul");
        static const OpApi imul_api("aclnnInplaceMul");
        static const OpApi iadd_api("aclnnInplaceAdd");
        static const OpApi sum_api("aclnnReduceSum");
        if (!bmm_api.valid() || !baddbmm_api.valid() || !copy_api.valid() ||
            !cast_api.valid() || !mul_api.valid() || !imul_api.valid() ||
            !iadd_api.valid() || !sum_api.valid()) {
            set_fused_error("tp_npu_gdn_chunk_scan_bwd: required aclnn ops unavailable");
            return -1;
        }
        aclDataType mat_acl_dt = ACL_DT_UNDEFINED;
        DType mat_tp_dt = DType::Float32;
        if (!map_acl_dtype(mat_dtype_code, &mat_acl_dt, &mat_tp_dt)) {
            set_fused_error("tp_npu_gdn_chunk_scan_bwd: unsupported mat dtype");
            return -1;
        }
        const bool low_prec = (mat_tp_dt != DType::Float32);
        const size_t elem_sz = low_prec ? 2u : 4u;
        const int64_t two_c = 2 * c_len;
        const size_t chunk_cdv_bytes = static_cast<size_t>(bh * c_len * dv) * elem_sz;
        const size_t chunk_2cdk_bytes = static_cast<size_t>(bh * two_c * dk) * elem_sz;
        const size_t chunk_dkc_bytes = static_cast<size_t>(bh * dk * c_len) * elem_sz;
        const size_t chunk_le_bytes = static_cast<size_t>(bh) * 4u;
        const size_t state_bytes = static_cast<size_t>(bh * dk * dv) * 4u;
        constexpr int kF32 = 6;
        constexpr int8_t kCubeMath = 0;

        AclArgs sargs;
        const AclScalarRef one_m = sargs.scalar(Scalar(1.0), mat_tp_dt);
        const AclScalarRef one_f = sargs.scalar(Scalar(1.0), DType::Float32);
        const AclIntArrayRef sum_dims = sargs.ints({1, 2});

        // Hoisted intra-chunk gradients across all NC * BH chunks:
        //   grad_attn  = grad_out @ v_new^T
        //   grad_v_new = attn^T @ grad_out
        const int64_t total_chunks = nc * bh;
        const int64_t sh_cdv_all[3] = {total_chunks, c_len, dv};
        const int64_t st_cdv_all[3] = {c_len * dv, dv, 1};
        const int64_t sh_dvc_all[3] = {total_chunks, dv, c_len};
        const int64_t st_dvc_all[3] = {c_len * dv, 1, dv};
        const int64_t sh_cc_all[3] = {total_chunks, c_len, c_len};
        const int64_t st_cc_all[3] = {c_len * c_len, c_len, 1};
        const int64_t st_cc_t_all[3] = {c_len * c_len, 1, c_len};
        {
            RawAclTensor go_all, vn_t_all, gatt_all, att_t_all, gvn_all;
            if (!go_all.init(grad_out_ptr, sh_cdv_all, st_cdv_all, 3, mat_dtype_code) ||
                !vn_t_all.init(v_new_ptr, sh_dvc_all, st_dvc_all, 3, mat_dtype_code) ||
                !gatt_all.init(grad_attn_ptr, sh_cc_all, st_cc_all, 3, mat_dtype_code) ||
                !att_t_all.init(attn_ptr, sh_cc_all, st_cc_t_all, 3, mat_dtype_code) ||
                !gvn_all.init(grad_v_new_ptr, sh_cdv_all, st_cdv_all, 3, mat_dtype_code)) {
                set_fused_error("tp_npu_gdn_chunk_scan_bwd: invalid hoisted descriptor");
                return -1;
            }
            bmm_api.run(device, go_all.ref, vn_t_all.ref, gatt_all.ref, kCubeMath);
            bmm_api.run(device, att_t_all.ref, go_all.ref, gvn_all.ref, kCubeMath);
        }

        const int64_t sh_cdv[3] = {bh, c_len, dv};
        const int64_t st_cdv[3] = {c_len * dv, dv, 1};
        const int64_t sh_2cdv[3] = {bh, two_c, dv};
        const int64_t st_2cdv[3] = {two_c * dv, dv, 1};
        const int64_t sh_dvc[3] = {bh, dv, c_len};
        const int64_t st_dvc[3] = {c_len * dv, 1, dv};
        const int64_t sh_cdk[3] = {bh, c_len, dk};
        const int64_t sh_2cdk[3] = {bh, two_c, dk};
        const int64_t st_2cdk[3] = {two_c * dk, dk, 1};
        const int64_t sh_dk2c[3] = {bh, dk, two_c};
        const int64_t st_dk2c_from_2cdk[3] = {two_c * dk, 1, dk};
        const int64_t sh_dkc[3] = {bh, dk, c_len};
        const int64_t st_dkc[3] = {dk * c_len, c_len, 1};
        const int64_t st_cdk_from_dkc[3] = {dk * c_len, 1, c_len};
        const int64_t sh_dd[3] = {bh, dk, dv};
        const int64_t st_dd[3] = {dk * dv, dv, 1};
        const int64_t sh_dd_t[3] = {bh, dv, dk};
        const int64_t st_dd_t[3] = {dk * dv, 1, dv};
        const int64_t sh_le[3] = {bh, 1, 1};
        const int64_t st_le[3] = {1, 1, 1};
        const int64_t sh_gle[1] = {bh};
        const int64_t st_gle[1] = {1};

        RawAclTensor d_state_t, d_state_lo_t, st_lo_t, st_lo_t_tr;
        RawAclTensor go_gvn_t, go_gvn_top_t, go_gvn_bot_t, tmp_lo_t, tmp_f32_t;
        char* gogvn_base = static_cast<char*>(go_gvn_ptr);
        const size_t half_row_bytes = static_cast<size_t>(c_len * dv) * elem_sz;
        if (!d_state_t.init(d_state_ptr, sh_dd, st_dd, 3, kF32) ||
            !tmp_f32_t.init(tmp_s_f32_ptr, sh_dd, st_dd, 3, kF32) ||
            !go_gvn_t.init(gogvn_base, sh_2cdv, st_2cdv, 3, mat_dtype_code) ||
            !go_gvn_top_t.init(gogvn_base, sh_cdv, st_2cdv, 3, mat_dtype_code) ||
            !go_gvn_bot_t.init(gogvn_base + half_row_bytes, sh_cdv, st_2cdv, 3, mat_dtype_code)) {
            set_fused_error("tp_npu_gdn_chunk_scan_bwd: invalid state descriptor");
            return -1;
        }
        if (low_prec) {
            if (!st_lo_t.init(st_lo_ptr, sh_dd, st_dd, 3, mat_dtype_code) ||
                !st_lo_t_tr.init(st_lo_ptr, sh_dd_t, st_dd_t, 3, mat_dtype_code) ||
                !d_state_lo_t.init(dst_lo_ptr, sh_dd, st_dd, 3, mat_dtype_code) ||
                !tmp_lo_t.init(tmp_s_lo_ptr, sh_dd, st_dd, 3, mat_dtype_code)) {
                set_fused_error("tp_npu_gdn_chunk_scan_bwd: invalid scratch descriptor");
                return -1;
            }
        }

        char* go_base = static_cast<char*>(grad_out_ptr);
        char* qsnkc_base = static_cast<char*>(qs_nkc_ptr);
        char* le_base = static_cast<char*>(last_exp_ptr);
        char* kd_base = static_cast<char*>(kd_ptr);
        char* sh_base = static_cast<char*>(states_hist_ptr);
        char* vn_base = static_cast<char*>(v_new_ptr);
        char* gvn_base = static_cast<char*>(grad_v_new_ptr);
        char* gqskc_base = static_cast<char*>(grad_qs_kc_ptr);
        char* gle_base = static_cast<char*>(grad_le_ptr);
        char* gkd_base = static_cast<char*>(grad_kd_ptr);

        for (int64_t c = nc - 1; c >= 0; --c) {
            RawAclTensor go_c, vn_t_c, gvn_c, qsnkc_t_c, kd_t_c, le_c;
            RawAclTensor st_cur, st_cur_tr, gqskc_c, gle_c, gkd_c;
            if (!go_c.init(go_base + c * chunk_cdv_bytes, sh_cdv, st_cdv, 3, mat_dtype_code) ||
                !vn_t_c.init(vn_base + c * chunk_cdv_bytes, sh_dvc, st_dvc, 3, mat_dtype_code) ||
                !gvn_c.init(gvn_base + c * chunk_cdv_bytes, sh_cdv, st_cdv, 3, mat_dtype_code) ||
                !qsnkc_t_c.init(qsnkc_base + c * chunk_2cdk_bytes, sh_dk2c, st_dk2c_from_2cdk, 3, mat_dtype_code) ||
                !kd_t_c.init(kd_base + c * chunk_dkc_bytes, sh_cdk, st_cdk_from_dkc, 3, mat_dtype_code) ||
                !le_c.init(le_base + c * chunk_le_bytes, sh_le, st_le, 3, kF32) ||
                !st_cur.init(sh_base + c * state_bytes, sh_dd, st_dd, 3, kF32) ||
                !st_cur_tr.init(sh_base + c * state_bytes, sh_dd_t, st_dd_t, 3, kF32) ||
                !gqskc_c.init(gqskc_base + c * chunk_2cdk_bytes, sh_2cdk, st_2cdk, 3, mat_dtype_code) ||
                !gle_c.init(gle_base + c * chunk_le_bytes, sh_gle, st_gle, 1, kF32) ||
                !gkd_c.init(gkd_base + c * chunk_dkc_bytes, sh_dkc, st_dkc, 3, mat_dtype_code)) {
                set_fused_error("tp_npu_gdn_chunk_scan_bwd: invalid chunk descriptor");
                return -1;
            }
            if (low_prec) {
                cast_api.run(device, st_cur.ref, mat_acl_dt, st_lo_t.ref);
                cast_api.run(device, d_state_t.ref, mat_acl_dt, d_state_lo_t.ref);
            }
            const AclTensorRef& st_tr = low_prec ? st_lo_t_tr.ref : st_cur_tr.ref;
            const AclTensorRef& dst_gemm = low_prec ? d_state_lo_t.ref : d_state_t.ref;

            // 1. grad_v_new[c] += k_decay_t[c]^T @ d_state
            baddbmm_api.run(device, gvn_c.ref, kd_t_c.ref, dst_gemm,
                            one_m, one_m, gvn_c.ref, kCubeMath);
            // 2. grad_kd[c] = d_state @ v_new[c]^T
            bmm_api.run(device, dst_gemm, vn_t_c.ref, gkd_c.ref, kCubeMath);
            // 3. grad_last_exp[c] = sum_{Dk, Dv}(d_state * state[c]) (FP32)
            mul_api.run(device, d_state_t.ref, st_cur.ref, tmp_f32_t.ref);
            sum_api.run(device, tmp_f32_t.ref, sum_dims, false, ACL_FLOAT, gle_c.ref);
            // 4. Pack [go[c]; gvn[c]] -> fused 2*C BMMs for [gqs; -gkc] and d_state update!
            copy_api.run(device, go_gvn_top_t.ref, go_c.ref);
            copy_api.run(device, go_gvn_bot_t.ref, gvn_c.ref);
            bmm_api.run(device, go_gvn_t.ref, st_tr, gqskc_c.ref, kCubeMath);
            // 5. d_state (FP32) = d_state * last_exp[c] + [qs[c]^T, -kc[c]^T] @ [go[c]; gvn[c]]
            imul_api.run(device, d_state_t.ref, le_c.ref);
            if (low_prec) {
                bmm_api.run(device, qsnkc_t_c.ref, go_gvn_t.ref, tmp_lo_t.ref, kCubeMath);
                cast_api.run(device, tmp_lo_t.ref, ACL_FLOAT, tmp_f32_t.ref);
                iadd_api.run(device, d_state_t.ref, tmp_f32_t.ref, one_f);
            } else {
                baddbmm_api.run(device, d_state_t.ref, qsnkc_t_c.ref, go_gvn_t.ref,
                                one_f, one_f, d_state_t.ref, kCubeMath);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        set_fused_error(e.what());
        return -1;
    }
}

} // extern "C"
} // namespace npu
} // namespace tensorplay
