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
namespace {

thread_local std::string g_fused_error;

void set_fused_error(const std::string& msg) { g_fused_error = msg; }

// Compact dtype code shared with Python callers (matches distributed.py).
//   0: uint8, 1: int8, 2: int16, 3: int32, 4: int64,
//   5: float16, 6: float32, 7: bfloat16, 8: uint64, 9: bool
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

} // extern "C"
} // namespace npu
} // namespace tensorplay
