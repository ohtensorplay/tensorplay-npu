# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Layer 0 ``tensorplay.ops.mega``, ``tp.accelerator.Graph``, and VMM registration for Ascend NPU.

Binds CANN 9.2+ native ``aclnn`` primitives (``aclnnRmsNorm``,
``aclnnRotaryPositionEmbedding``, ``aclnnSwiGlu``, ``aclnnGroupedMatmulV5``,
``aclnnFusedInferAttentionScoreV5`` / ``aclnnFlashAttentionScore``,
``aclnnFusedAdamw``, native ``deform_conv2d``, and Cube/Vector fused CE),
native ``ACLGraph`` (``NPUGraph``), and CANN VMM probe into TensorPlay's
Layer 0 registries so every Mega runtime inherits Ascend NPU acceleration
without vendor-specific branches in Layer 1.
"""

from __future__ import annotations

import ctypes
import math
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

__all__ = [
    "NPU_MEGA_OPS",
    "register_graph_backend",
    "register_mega_backend",
    "register_mega_ops",
    "register_serve_backend",
    "register_vmm_backend",
    "unregister_mega_backend",
]

NPU_MEGA_OPS: tuple[str, ...] = (
    "paged_attention",
    "varlen_flash_attn",
    "rms_norm",
    "fused_rope",
    "swiglu",
    "grouped_mm",
    "w4a16_mm",
    "fp8_mm",
    "fused_ce",
    "fused_adamw",
    "deform_conv2d",
    "pinned_host_alloc",
    "dequantize_nf4",
)

_NF4_CODEBOOK_CACHE: dict[tuple[str, Any], tp.Tensor] = {}


def _is_npu_tensor(t: Any) -> bool:
    return isinstance(t, tp.Tensor) and t.device.type == "npu"


def _npu_dev_index(t: tp.Tensor) -> int:
    idx = getattr(t.device, "index", None)
    return 0 if idx is None else int(idx)


def _is_capturing() -> bool:
    from . import runtime

    try:
        return bool(runtime.is_current_stream_capturing())
    except Exception:
        return False


def _npu_rms_norm(
    x: tp.Tensor,
    weight: tp.Tensor | None = None,
    eps: float = 1e-6,
    *,
    normalized_shape: tuple[int, ...] | None = None,
) -> tp.Tensor:
    shape = normalized_shape if normalized_shape is not None else (int(x.shape[-1]),)
    return tp.rms_norm(x, shape, weight=weight, eps=eps)


def _npu_fused_rope(
    query: tp.Tensor,
    key: tp.Tensor,
    cos: tp.Tensor,
    sin: tp.Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
) -> tuple[tp.Tensor, tp.Tensor]:
    if not interleaved or (
        _is_npu_tensor(query)
        and cos.dim() in (1, 2)
        and int(cos.shape[-1]) * 2 == int(query.shape[-1])
    ):
        try:
            return tp.fused_rope(query, key, cos, sin, position_offset)
        except Exception:
            pass
    from tensorplay.ops.mega import _default_fused_rope

    return _default_fused_rope(
        query,
        key,
        cos,
        sin,
        position_offset=position_offset,
        interleaved=interleaved,
    )


def _npu_swiglu(x_or_gate: tp.Tensor, up: tp.Tensor | None = None) -> tp.Tensor:
    tp_ops = getattr(tp.ops, "tp", None)
    if up is None:
        silu_and_mul = getattr(tp, "silu_and_mul", None) or (
            getattr(tp_ops, "silu_and_mul", None) if tp_ops is not None else None
        )
        if callable(silu_and_mul):
            try:
                return silu_and_mul(x_or_gate)
            except Exception:
                pass
        gate, up_part = x_or_gate.chunk(2, dim=-1)
        return F.silu(gate) * up_part
    silu_mul = getattr(tp, "silu_mul", None) or (
        getattr(tp_ops, "silu_mul", None) if tp_ops is not None else None
    )
    if callable(silu_mul):
        try:
            return silu_mul(x_or_gate, up)
        except Exception:
            pass
    return F.silu(x_or_gate) * up


def _npu_grouped_mm(
    input: tp.Tensor,
    mat2: tp.Tensor,
    offs: tp.Tensor | None = None,
) -> tp.Tensor:
    if offs is not None:
        try:
            return tp.grouped_mm(input, mat2, offs)
        except Exception:
            pass
    from tensorplay.ops.mega import _default_grouped_mm

    return _default_grouped_mm(input, mat2, offs)


def _try_paged_attention_fia_v5(
    q4: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    block_table: tp.Tensor,
    seqused_k: tp.Tensor,
    *,
    attn_scale: float,
    causal: bool,
) -> tp.Tensor | None:
    batch, num_heads, q_len, head_dim = (int(d) for d in q4.shape)
    block_size = int(key_cache.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    v_dim = int(value_cache.shape[3])
    if (
        not _is_npu_tensor(q4)
        or q4.dtype not in (tp.float16, tp.bfloat16)
        or key_cache.dtype != q4.dtype
        or value_cache.dtype != q4.dtype
        or head_dim != v_dim
        or head_dim <= 0
        or head_dim > 512
        or (head_dim % 16) != 0
        or block_size <= 0
        or (block_size % 16) != 0
        or num_kv_heads <= 0
        or (num_heads % num_kv_heads) != 0
        or (causal and q_len > 1)
        or _is_capturing()
    ):
        return None
    from . import distributed as _dist

    lib = _dist._bindings()
    if lib.tp_npu_paged_attention_fia_v5_available() == 0:
        return None

    seq_kv_vals = [int(v) for v in seqused_k.to("cpu").reshape(-1).tolist()]
    if len(seq_kv_vals) != batch or any(v <= 0 for v in seq_kv_vals):
        return None

    dev = _npu_dev_index(q4)
    q_in = q4 if q4.is_contiguous() else q4.contiguous()
    # CANN 9.2 FIA V5 paged KV layout: [num_blocks, block_size, H_kv * D]
    num_blocks = int(key_cache.shape[0])
    kc_base = key_cache if key_cache.is_contiguous() else key_cache.contiguous()
    vc_base = value_cache if value_cache.is_contiguous() else value_cache.contiguous()
    kc = kc_base.view(num_blocks, block_size, num_kv_heads * head_dim)
    vc = vc_base.view(num_blocks, block_size, num_kv_heads * head_dim)
    bt = (
        block_table
        if block_table.dtype == tp.int32 and block_table.is_contiguous()
        else block_table.to(tp.int32).contiguous()
    )
    out = tp.empty(q_in.shape, dtype=q_in.dtype, device=q_in.device)

    dt_code = _dist._dtype_code(q_in)
    q_sh, q_st = _dist._i64_array(q_in.shape), _dist._i64_array(q_in.stride())
    k_sh, k_st = _dist._i64_array(kc.shape), _dist._i64_array(kc.stride())
    v_sh, v_st = _dist._i64_array(vc.shape), _dist._i64_array(vc.stride())
    bt_sh, bt_st = _dist._i64_array(bt.shape), _dist._i64_array(bt.stride())
    o_sh, o_st = _dist._i64_array(out.shape), _dist._i64_array(out.stride())
    seq_kv_arr = _dist._i64_array(seq_kv_vals)

    rc = lib.tp_npu_paged_attention_fia_v5(
        _dist._handle(q_in), q_sh, q_st, q_in.dim(), dt_code,
        _dist._handle(kc), k_sh, k_st, kc.dim(),
        _dist._handle(vc), v_sh, v_st, vc.dim(),
        _dist._handle(bt), bt_sh, bt_st, bt.dim(),
        seq_kv_arr, len(seq_kv_vals),
        None, 0,
        num_heads, num_kv_heads, float(attn_scale),
        block_size, 0, 2147483647, 2147483647,
        0, b"BNSD",
        _dist._handle(out), o_sh, o_st, out.dim(),
        dev,
    )
    if rc != 0:
        return None
    return out


def _npu_paged_attention(
    query: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    block_table: tp.Tensor,
    seqused_k: tp.Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> tp.Tensor:
    """Single-kernel CANN 9.2 FIA V5 paged attention with zero-sync vectorized fallback."""
    squeeze_q = query.dim() == 3
    q4 = query.unsqueeze(2) if squeeze_q else query
    batch, num_heads, q_len, head_dim = (int(d) for d in q4.shape)
    block_size = int(key_cache.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    v_dim = int(value_cache.shape[3])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    # Fast Path 1: single-kernel CANN 9.2 aclnnFusedInferAttentionScoreV5 paged attention.
    if softcap == 0.0 and window_size == (-1, -1):
        fia_out = _try_paged_attention_fia_v5(
            q4,
            key_cache,
            value_cache,
            block_table,
            seqused_k,
            attn_scale=attn_scale,
            causal=causal,
        )
        if fia_out is not None:
            return fia_out.squeeze(2) if squeeze_q else fia_out

    if not _is_npu_tensor(q4):
        from tensorplay.ops.mega import _default_paged_attention

        return _default_paged_attention(
            query,
            key_cache,
            value_cache,
            block_table,
            seqused_k,
            scale=scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
        )

    # Fast Path 2: 100% vectorized, zero-.item() device gather + masked SDPA
    # (ACLGraph-capturable, zero host syncs, zero host fallbacks).
    max_blocks = int(block_table.shape[1])
    max_kv = max_blocks * block_size
    dev = q4.device
    flat_k = key_cache.reshape(-1, num_kv_heads, head_dim)
    flat_v = value_cache.reshape(-1, num_kv_heads, v_dim)
    offsets = tp.arange(block_size, device=dev, dtype=tp.int64)
    slots = (
        block_table.to(tp.int64).unsqueeze(-1) * block_size
        + offsets.reshape(1, 1, block_size)
    ).reshape(-1)
    kb = (
        flat_k.index_select(0, slots)
        .reshape(batch, max_kv, num_kv_heads, head_dim)
        .transpose(1, 2)
    )
    vb = (
        flat_v.index_select(0, slots)
        .reshape(batch, max_kv, num_kv_heads, v_dim)
        .transpose(1, 2)
    )

    seq_k = seqused_k.to(tp.int64).reshape(batch, 1, 1, 1)
    k_pos = tp.arange(max_kv, device=dev, dtype=tp.int64).reshape(1, 1, 1, max_kv)
    valid = k_pos < seq_k  # [B, 1, 1, max_kv] True = keep
    if q_len > 1 or window_size != (-1, -1):
        q_pos = (
            seq_k - q_len
            + tp.arange(q_len, device=dev, dtype=tp.int64).reshape(1, 1, q_len, 1)
        )
        if causal:
            valid = valid & (k_pos <= q_pos)
        win_l, win_r = window_size
        if win_l >= 0:
            valid = valid & ((q_pos - k_pos) <= win_l)
        if win_r >= 0:
            valid = valid & ((k_pos - q_pos) <= win_r)
    elif q_len == 1:
        valid = valid.expand(batch, 1, 1, max_kv)

    can_flash = (
        softcap == 0.0
        and head_dim == v_dim
        and (head_dim % 16) == 0
        and head_dim <= 512
        and num_heads % num_kv_heads == 0
        and q4.dtype in (tp.float16, tp.bfloat16, tp.float32)
    )
    if can_flash:
        ob = F.scaled_dot_product_attention(
            q4,
            kb,
            vb,
            attn_mask=valid,
            scale=attn_scale,
            is_causal=False,
            enable_gqa=(num_heads != num_kv_heads),
        )
        result = ob.to(q4.dtype)
        return result.squeeze(2) if squeeze_q else result

    repeat_factor = num_heads // num_kv_heads if num_heads % num_kv_heads == 0 else 1
    if repeat_factor > 1:
        kb = kb.repeat_interleave(repeat_factor, dim=1)
        vb = vb.repeat_interleave(repeat_factor, dim=1)
    scores = tp.matmul(q4.float(), kb.float().transpose(-2, -1)) * attn_scale
    if softcap > 0.0:
        scores = tp.tanh(scores / softcap) * softcap
    scores = scores.masked_fill(valid.logical_not(), float("-inf"))
    probs = F.softmax(scores, dim=-1).to(vb.dtype)
    result = tp.matmul(probs, vb).to(q4.dtype)
    return result.squeeze(2) if squeeze_q else result


def _try_varlen_flash_attn_tnd(
    query: tp.Tensor,
    key: tp.Tensor,
    value: tp.Tensor,
    cu_seqlens_q: tp.Tensor,
    cu_seqlens_k: tp.Tensor | None,
    *,
    scale: float | None,
    causal: bool,
    window_size: tuple[int, int],
    seqused_k: tp.Tensor | None,
    block_table: tp.Tensor | None,
    return_aux: Any,
) -> tp.Tensor | None:
    if (
        not _is_npu_tensor(query)
        or query.dim() != 3
        or key.dim() != 3
        or value.dim() != 3
        or query.dtype not in (tp.float16, tp.bfloat16, tp.float32)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or window_size != (-1, -1)
        or seqused_k is not None
        or block_table is not None
        or return_aux is not None
        or _is_capturing()
    ):
        return None
    total_q, num_heads, head_dim = (int(d) for d in query.shape)
    num_kv_heads = int(key.shape[1])
    if (
        total_q <= 0
        or head_dim <= 0
        or head_dim > 512
        or (head_dim % 16) != 0
        or num_kv_heads <= 0
        or (num_heads % num_kv_heads) != 0
        or int(key.shape[2]) != head_dim
        or key.shape != value.shape
    ):
        return None

    from . import distributed as _dist

    lib = _dist._bindings()
    if lib.tp_npu_varlen_flash_attn_available() == 0:
        return None

    cu_q_vals = [int(v) for v in cu_seqlens_q.to("cpu").reshape(-1).tolist()]
    cu_k_src = cu_seqlens_k if cu_seqlens_k is not None else cu_seqlens_q
    cu_k_vals = [int(v) for v in cu_k_src.to("cpu").reshape(-1).tolist()]
    if len(cu_q_vals) < 2 or len(cu_q_vals) != len(cu_k_vals):
        return None
    # CANN TND actualSeqQLen / actualSeqKvLen are cumulative lengths excluding leading 0.
    act_q = cu_q_vals[1:]
    act_k = cu_k_vals[1:]
    if act_q[-1] != total_q or act_k[-1] != int(key.shape[0]):
        return None

    dev = _npu_dev_index(query)
    q_in = query if query.is_contiguous() else query.contiguous()
    k_in = key if key.is_contiguous() else key.contiguous()
    v_in = value if value.is_contiguous() else value.contiguous()
    smax = tp.empty((total_q, num_heads, 8), dtype=tp.float32, device=q_in.device)
    ssum = tp.empty((total_q, num_heads, 8), dtype=tp.float32, device=q_in.device)
    out = tp.empty(q_in.shape, dtype=q_in.dtype, device=q_in.device)

    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    sparse_mode = 3 if causal else 0
    next_tokens = 0 if causal else 2147483647
    inner_precise = 2 if q_in.dtype == tp.float32 else 0

    dt_code = _dist._dtype_code(q_in)
    rc = lib.tp_npu_varlen_flash_attn(
        _dist._handle(q_in), _dist._i64_array(q_in.shape), _dist._i64_array(q_in.stride()),
        q_in.dim(), dt_code,
        _dist._handle(k_in), _dist._i64_array(k_in.shape), _dist._i64_array(k_in.stride()),
        k_in.dim(),
        _dist._handle(v_in), _dist._i64_array(v_in.shape), _dist._i64_array(v_in.stride()),
        v_in.dim(),
        _dist._i64_array(act_q), len(act_q),
        _dist._i64_array(act_k), len(act_k),
        num_heads, float(attn_scale),
        sparse_mode, 2147483647, next_tokens, inner_precise,
        _dist._handle(smax), _dist._i64_array(smax.shape), _dist._i64_array(smax.stride()),
        smax.dim(),
        _dist._handle(ssum), _dist._i64_array(ssum.shape), _dist._i64_array(ssum.stride()),
        ssum.dim(),
        _dist._handle(out), _dist._i64_array(out.shape), _dist._i64_array(out.stride()),
        out.dim(),
        dev,
    )
    if rc != 0:
        return None
    return out


def _npu_varlen_flash_attn(
    query: tp.Tensor,
    key: tp.Tensor,
    value: tp.Tensor,
    cu_seqlens_q: tp.Tensor,
    cu_seqlens_k: tp.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    enable_gqa: bool = False,
    seqused_k: tp.Tensor | None = None,
    block_table: tp.Tensor | None = None,
    return_aux: Any = None,
) -> Any:
    """Dispatch packed variable-length attention through CANN 9.2 FlashAttentionVarLenScore."""
    tnd_out = _try_varlen_flash_attn_tnd(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        seqused_k=seqused_k,
        block_table=block_table,
        return_aux=return_aux,
    )
    if tnd_out is not None:
        return tnd_out

    from tensorplay.ops.mega import _default_varlen_flash_attn

    return _default_varlen_flash_attn(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        enable_gqa=enable_gqa,
        seqused_k=seqused_k,
        block_table=block_table,
        return_aux=return_aux,
    )


def _npu_w4a16_mm(
    x: tp.Tensor,
    qweight: tp.Tensor,
    scales: tp.Tensor,
    zeros: tp.Tensor | None = None,
    *,
    group_size: int = 128,
    bias: tp.Tensor | None = None,
    out_dtype: Any = None,
) -> tp.Tensor:
    if _is_npu_tensor(x) and _is_npu_tensor(qweight):
        compute_dtype = out_dtype if out_dtype is not None else x.dtype
        n_out = int(qweight.shape[0])
        if qweight.dtype == tp.uint8:
            # Native device bitwise unpack via aclnnRightShift / aclnnBitwiseAnd.
            lo = (qweight & 0x0F).to(tp.float32)
            hi = (qweight >> 4).to(tp.float32)
            unpacked = tp.stack((lo, hi), dim=-1).reshape(n_out, -1)
        elif qweight.dtype == tp.int32:
            nibbles = [((qweight >> (4 * i)) & 0x0F).to(tp.float32) for i in range(8)]
            unpacked = tp.stack(nibbles, dim=-1).reshape(n_out, -1)
        else:
            unpacked = qweight.to(tp.float32)

        k_in = int(unpacked.shape[1])
        n_groups = k_in // group_size
        grouped = unpacked.reshape(n_out, n_groups, group_size)
        s = scales.to(tp.float32).reshape(n_out, n_groups, 1)
        z = zeros.to(tp.float32).reshape(n_out, n_groups, 1) if zeros is not None else 8.0
        w = ((grouped - z) * s).reshape(n_out, k_in).to(compute_dtype)
        return F.linear(
            x.to(compute_dtype), w, bias.to(compute_dtype) if bias is not None else None
        )

    from tensorplay.ops.mega import _default_w4a16_mm

    return _default_w4a16_mm(
        x,
        qweight,
        scales,
        zeros=zeros,
        group_size=group_size,
        bias=bias,
        out_dtype=out_dtype,
    )


def _npu_fp8_mm(
    x: tp.Tensor,
    weight: tp.Tensor,
    scale_a: tp.Tensor,
    scale_b: tp.Tensor,
    *,
    bias: tp.Tensor | None = None,
    out_dtype: Any = None,
    use_fast_accum: bool = False,
) -> tp.Tensor:
    target_dtype = out_dtype if out_dtype is not None else tp.bfloat16
    if _is_npu_tensor(x) and _is_npu_tensor(weight):
        dt_name_x = str(x.dtype).rsplit(".", 1)[-1].lower()
        dt_name_w = str(weight.dtype).rsplit(".", 1)[-1].lower()
        if dt_name_x == dt_name_w and dt_name_x in ("int8", "float8_e4m3fn", "float8_e5m2"):
            try:
                from . import distributed as _dist

                lib = _dist._bindings()
                x_in = x if x.is_contiguous() else x.contiguous()
                w_in = weight if weight.is_contiguous() else weight.contiguous()
                dev = _npu_dev_index(x_in)
                n_cols = int(w_in.shape[-1])
                sa = scale_a.to(tp.float32).contiguous()
                sb = scale_b.to(tp.float32).contiguous()
                if sb.numel() == 1:
                    sb = sb.reshape(1).expand(n_cols).contiguous()
                else:
                    sb = sb.reshape(-1)
                x1_scale = sa.reshape(-1) if sa.numel() > 1 else None
                if x1_scale is None and sa.numel() == 1:
                    sb = (sb * sa.reshape(1)).contiguous()
                out_shape = (*x_in.shape[:-1], n_cols)
                out = tp.empty(out_shape, dtype=target_dtype, device=x_in.device)
                bias_in = (
                    bias.to(target_dtype).contiguous()
                    if bias is not None and target_dtype in (tp.float16, tp.bfloat16)
                    else None
                )
                rc = lib.tp_npu_quant_matmul(
                    _dist._handle(x_in), _dist._i64_array(x_in.shape),
                    _dist._i64_array(x_in.stride()), x_in.dim(), _dist._dtype_code(x_in),
                    _dist._handle(w_in), _dist._i64_array(w_in.shape),
                    _dist._i64_array(w_in.stride()), w_in.dim(), _dist._dtype_code(w_in),
                    _dist._handle(sb), _dist._i64_array(sb.shape),
                    _dist._i64_array(sb.stride()), sb.dim(), _dist._dtype_code(sb),
                    _dist._handle(x1_scale) if x1_scale is not None else ctypes.c_void_p(0),
                    _dist._i64_array(x1_scale.shape) if x1_scale is not None else None,
                    _dist._i64_array(x1_scale.stride()) if x1_scale is not None else None,
                    x1_scale.dim() if x1_scale is not None else 0,
                    _dist._dtype_code(x1_scale) if x1_scale is not None else 0,
                    _dist._handle(bias_in) if bias_in is not None else ctypes.c_void_p(0),
                    _dist._i64_array(bias_in.shape) if bias_in is not None else None,
                    _dist._i64_array(bias_in.stride()) if bias_in is not None else None,
                    bias_in.dim() if bias_in is not None else 0,
                    _dist._dtype_code(bias_in) if bias_in is not None else 0,
                    0, 0, 0,
                    _dist._handle(out), _dist._i64_array(out.shape),
                    _dist._i64_array(out.stride()), out.dim(), _dist._dtype_code(out),
                    dev,
                )
                if rc == 0:
                    if bias is not None and bias_in is None:
                        out = out + bias.to(target_dtype)
                    return out
            except Exception:
                pass

    from tensorplay.ops.mega import _default_fp8_mm

    return _default_fp8_mm(
        x,
        weight,
        scale_a,
        scale_b,
        bias=bias,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )


def _try_native_cross_entropy_loss(
    logits: tp.Tensor,
    target: tp.Tensor,
    *,
    weight: tp.Tensor | None,
    reduction: str,
    ignore_index: int,
    label_smoothing: float,
) -> tp.Tensor | None:
    if (
        not _is_npu_tensor(logits)
        or not _is_npu_tensor(target)
        or logits.requires_grad
        or logits.dim() != 2
        or target.dim() != 1
        or int(logits.shape[0]) != int(target.shape[0])
        or logits.numel() < 65536
        or logits.dtype not in (tp.float16, tp.bfloat16, tp.float32)
        or reduction not in ("mean", "sum", "none")
    ):
        return None
    from . import distributed as _dist

    lib = _dist._bindings()
    if lib.tp_npu_cross_entropy_loss_available() == 0:
        return None

    dev = _npu_dev_index(logits)
    x_in = logits if logits.is_contiguous() else logits.contiguous()
    t_in = (
        target
        if target.dtype == tp.int64 and target.is_contiguous()
        else target.to(tp.int64).contiguous()
    )
    w_in = (
        weight.to(tp.float32).contiguous()
        if weight is not None
        else None
    )
    loss_shape = (int(x_in.shape[0]),) if reduction == "none" else ()
    loss_dt = x_in.dtype
    loss = tp.empty(loss_shape, dtype=loss_dt, device=x_in.device)
    log_prob = tp.empty(x_in.shape, dtype=loss_dt, device=x_in.device)
    zloss = tp.empty(loss_shape, dtype=loss_dt, device=x_in.device)
    lse = tp.empty((int(x_in.shape[0]),), dtype=loss_dt, device=x_in.device)

    rc = lib.tp_npu_cross_entropy_loss(
        _dist._handle(x_in), _dist._i64_array(x_in.shape), _dist._i64_array(x_in.stride()),
        x_in.dim(), _dist._dtype_code(x_in),
        _dist._handle(t_in), _dist._i64_array(t_in.shape), _dist._i64_array(t_in.stride()),
        t_in.dim(), _dist._dtype_code(t_in),
        _dist._handle(w_in) if w_in is not None else ctypes.c_void_p(0),
        _dist._i64_array(w_in.shape) if w_in is not None else None,
        _dist._i64_array(w_in.stride()) if w_in is not None else None,
        w_in.dim() if w_in is not None else 0,
        _dist._dtype_code(w_in) if w_in is not None else 0,
        reduction.encode("ascii"), int(ignore_index), float(label_smoothing),
        _dist._handle(loss), _dist._i64_array(loss.shape), _dist._i64_array(loss.stride()),
        loss.dim(), _dist._dtype_code(loss),
        _dist._handle(log_prob), _dist._i64_array(log_prob.shape),
        _dist._i64_array(log_prob.stride()), log_prob.dim(), _dist._dtype_code(log_prob),
        _dist._handle(zloss), _dist._i64_array(zloss.shape), _dist._i64_array(zloss.stride()),
        zloss.dim(),
        _dist._handle(lse), _dist._i64_array(lse.shape), _dist._i64_array(lse.stride()),
        lse.dim(),
        dev,
    )
    if rc != 0:
        return None
    return loss


def _npu_fused_ce(
    input_or_logits: tp.Tensor,
    target: tp.Tensor,
    *,
    linear_weight: tp.Tensor | None = None,
    linear_bias: tp.Tensor | None = None,
    weight: tp.Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> tp.Tensor:
    if linear_weight is None:
        native = _try_native_cross_entropy_loss(
            input_or_logits,
            target,
            weight=weight,
            reduction=reduction,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        if native is not None:
            return native

    from tensorplay.ops.mega import _default_fused_ce

    return _default_fused_ce(
        input_or_logits,
        target,
        linear_weight=linear_weight,
        linear_bias=linear_bias,
        weight=weight,
        reduction=reduction,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def _npu_fused_adamw(
    params: list[tp.Tensor],
    grads: list[tp.Tensor],
    exp_avgs: list[tp.Tensor],
    exp_avg_sqs: list[tp.Tensor],
    state_steps: list[tp.Tensor],
    *,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
    amsgrad: bool = False,
    max_exp_avg_sqs: list[tp.Tensor] | None = None,
    maximize: bool = False,
    grad_scale: tp.Tensor | None = None,
    found_inf: tp.Tensor | None = None,
) -> None:
    if not params:
        return
    max_list = max_exp_avg_sqs if max_exp_avg_sqs is not None else []
    fused_fn = getattr(tp, "_fused_adamw_", None)
    if callable(fused_fn) and params[0].device.type == "npu":
        try:
            # Increment state_steps prior to _fused_adamw_ (matches optim.AdamW contract).
            if state_steps:
                if state_steps[0].device.type == "npu":
                    tp._foreach_add_(state_steps, 1.0)
                else:
                    for st in state_steps:
                        st.add_(1.0)
            fused_fn(
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_list,
                state_steps,
                amsgrad=bool(amsgrad),
                lr=float(lr),
                beta1=float(beta1),
                beta2=float(beta2),
                weight_decay=float(weight_decay),
                eps=float(eps),
                maximize=bool(maximize),
                grad_scale=grad_scale,
                found_inf=found_inf,
            )
            if found_inf is not None and state_steps:
                tp._foreach_sub_(state_steps, [found_inf] * len(state_steps))
            return
        except Exception:
            pass
    from tensorplay.ops.mega import _default_fused_adamw

    _default_fused_adamw(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        state_steps,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        amsgrad=amsgrad,
        max_exp_avg_sqs=max_exp_avg_sqs,
        maximize=maximize,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )


def _pair(val: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(val, int):
        return (val, val)
    return (int(val[0]), int(val[1]))


def _npu_deform_conv2d(
    input: tp.Tensor,
    offset: tp.Tensor,
    weight: tp.Tensor,
    bias: tp.Tensor | None = None,
    stride: tuple[int, int] | int = (1, 1),
    padding: tuple[int, int] | int = (0, 0),
    dilation: tuple[int, int] | int = (1, 1),
    mask: tp.Tensor | None = None,
) -> tp.Tensor:
    out_channels = int(weight.shape[0])
    in_per_group = int(weight.shape[1])
    groups = int(input.shape[1]) // in_per_group if in_per_group > 0 else 0
    if in_per_group <= 0 or int(input.shape[1]) % in_per_group != 0:
        raise ValueError(
            f"Expected input channels to be a multiple of weight channels, "
            f"got {int(input.shape[1])} and {in_per_group}"
        )
    if groups <= 0 or out_channels % groups != 0:
        raise ValueError(
            f"Expected output channels to be a multiple of groups, "
            f"got {out_channels} and {groups}"
        )
    kh, kw = int(weight.shape[-2]), int(weight.shape[-1])
    if int(offset.shape[1]) == 0 or int(offset.shape[1]) % (2 * kh * kw) != 0:
        raise ValueError(
            f"Expected offset channels to be a multiple of 2 * kh * kw, "
            f"got {int(offset.shape[1])}"
        )
    use_mask = mask is not None
    if use_mask and int(mask.shape[1]) % (kh * kw) != 0:
        raise ValueError(
            f"Expected mask channels to be a multiple of kh * kw, got {int(mask.shape[1])}"
        )
    mask_t = (
        mask
        if mask is not None
        else tp.zeros((int(input.shape[0]), 1), dtype=input.dtype, device=input.device)
    )
    bias_t = (
        bias
        if bias is not None
        else tp.zeros((out_channels,), dtype=input.dtype, device=input.device)
    )
    offset_groups = int(offset.shape[1]) // (2 * kh * kw)
    return tp.functional.deform_conv2d(
        input,
        weight,
        offset,
        mask_t,
        bias_t,
        _pair(stride),
        _pair(padding),
        _pair(dilation),
        groups,
        offset_groups,
        use_mask,
    )


def _npu_pinned_host_alloc(
    shape_or_numel: int | tuple[int, ...] | list[int],
    dtype: Any = None,
    *,
    require_pinned: bool = False,
) -> tp.Tensor:
    shape = (
        (int(shape_or_numel),)
        if isinstance(shape_or_numel, int)
        else tuple(int(s) for s in shape_or_numel)
    )
    dt = dtype if dtype is not None else tp.uint8
    base = tp.empty(shape, dtype=dt, device="cpu")
    from . import is_loaded

    if is_loaded():
        try:
            pinned = base.pin_memory()
            if bool(pinned.is_pinned()):
                return pinned
        except Exception:
            pass
    if require_pinned:
        raise RuntimeError(
            "Pinned host allocation requested but Ascend pinned allocator is unavailable"
        )
    return base


def _npu_dequantize_nf4(
    state: dict[str, Any],
    *,
    dtype: Any | None = None,
    codebook: tp.Tensor | None = None,
) -> tp.Tensor:
    packed_t = state["packed"]
    if _is_npu_tensor(packed_t):
        from tensorplay.ops.mega import NF4_CODEBOOK

        rows = int(state["out_features"])
        columns = int(state["in_features"])
        block = int(state["block_size"])
        n_blocks = columns // block
        work_dtype = tp.float32
        device = packed_t.device

        if state.get("double_quant", True):
            sb = int(state["scaler_block_size"])
            n_scaler_blocks = n_blocks // sb
            scales = state["quantized_scalers"].to(work_dtype).reshape(rows, n_scaler_blocks, sb)
            scales = scales / state["quantization_factor"].unsqueeze(-1)
            absmax = (scales.reshape(rows, n_blocks) + state["scaler_mean"]).clamp(min=1.0e-8)
        else:
            absmax = state["quantized_scalers"].to(work_dtype).clamp(min=1.0e-8)

        packed = packed_t.reshape(rows, n_blocks, block // 2)
        # Native device bitwise unpack via aclnnRightShift / aclnnBitwiseAnd.
        codes = tp.stack(((packed >> 4), (packed & 15)), dim=-1).reshape(
            rows, n_blocks, block
        ).long()
        if codebook is not None:
            cb = codebook
        else:
            cache_key = (str(device), work_dtype)
            cb = _NF4_CODEBOOK_CACHE.get(cache_key)
            if cb is None:
                cb = tp.tensor(NF4_CODEBOOK, dtype=work_dtype, device=device)
                _NF4_CODEBOOK_CACHE[cache_key] = cb
        values = F.embedding(codes, cb.unsqueeze(-1)).squeeze(-1)
        dense = (values * absmax.unsqueeze(-1)).reshape(rows, columns)
        return dense if dtype is None or dense.dtype == dtype else dense.to(dtype)

    from tensorplay.ops.mega import _default_dequantize_nf4

    return _default_dequantize_nf4(state, dtype=dtype, codebook=codebook)


_OP_TABLE: dict[str, Any] = {
    "paged_attention": _npu_paged_attention,
    "varlen_flash_attn": _npu_varlen_flash_attn,
    "rms_norm": _npu_rms_norm,
    "fused_rope": _npu_fused_rope,
    "swiglu": _npu_swiglu,
    "grouped_mm": _npu_grouped_mm,
    "w4a16_mm": _npu_w4a16_mm,
    "fp8_mm": _npu_fp8_mm,
    "fused_ce": _npu_fused_ce,
    "fused_adamw": _npu_fused_adamw,
    "deform_conv2d": _npu_deform_conv2d,
    "pinned_host_alloc": _npu_pinned_host_alloc,
    "dequantize_nf4": _npu_dequantize_nf4,
}


def _probe_npu_vmm(_device: Any = None) -> bool:
    from . import _LIB, is_loaded

    if not is_loaded() or _LIB is None:
        return False
    try:
        return bool(_LIB.tp_npu_expandable_segments_enabled())
    except Exception:
        return False


def register_mega_ops(*, priority: int = 10) -> tuple[str, ...]:
    """Register all canonical Ascend NPU primitives with ``tensorplay.ops.mega``."""
    from tensorplay.ops.mega import register_mega_op

    registered: list[str] = []
    for name, fn in _OP_TABLE.items():
        register_mega_op(name, "npu", fn, priority=priority, overwrite=True)
        registered.append(name)
    return tuple(registered)


def register_graph_backend() -> bool:
    """Register ``NPUGraph`` (ACLGraph) with ``tensorplay.accelerator``."""
    register_fn = getattr(tp.accelerator, "register_graph_backend", None)
    if not callable(register_fn):
        return False
    from . import runtime

    register_fn(
        "npu",
        runtime.NPUGraph,
        pool_handle_fn=runtime.graph_pool_handle,
        is_capturing_fn=runtime.is_current_stream_capturing,
        context_fn=runtime.graph,
    )
    return True


def register_vmm_backend() -> bool:
    """Register the CANN VMM probe with ``tensorplay.nn.cache``."""
    from tensorplay.nn import cache as _cache_mod

    register_fn = getattr(_cache_mod, "register_vmm_backend", None)
    if not callable(register_fn):
        return False
    register_fn("npu", _probe_npu_vmm)
    return True


def _compile_npu_serve(
    module: Any,
    *,
    dynamic: bool = False,
    options: dict[str, Any] | None = None,
) -> Any:
    opts = dict(options) if options else {}
    return tp.compile(module, backend="npu", dynamic=dynamic, options=opts or None)


def _npu_serve_available(dev_type: str) -> bool:
    if dev_type != "npu":
        return False
    from . import _builder, is_loaded

    return bool(is_loaded() or _builder.available())


def register_serve_backend(*, priority: int = 50) -> bool:
    """Register Ascend NPU Stax+ACLGraph compiler with ``tensorplay.serve``."""
    try:
        from tensorplay.serve import backends as _serve_backends
    except Exception:
        return False
    reg_fn = getattr(_serve_backends, "register_serve_backend", None)
    if not callable(reg_fn):
        return False
    reg_fn(
        "npu",
        compile_fn=_compile_npu_serve,
        is_available_fn=_npu_serve_available,
        priority=priority,
        device_types=("npu",),
        supports_graph_capture=True,
    )
    return True


def register_mega_backend(*, priority: int = 10) -> dict[str, Any]:
    """Register Ascend NPU ops, ACLGraph, VMM probe, and GraphRuntime backend."""
    ops = register_mega_ops(priority=priority)
    graph_ok = register_graph_backend()
    vmm_ok = register_vmm_backend()
    serve_ok = register_serve_backend()
    return {
        "backend": "npu",
        "ops": ops,
        "graph_registered": graph_ok,
        "vmm_registered": vmm_ok,
        "serve_registered": serve_ok,
    }


def unregister_mega_backend() -> None:
    """Remove Ascend NPU registrations from Layer 0 registries."""
    from tensorplay.ops.mega import unregister_mega_op

    for name in _OP_TABLE:
        unregister_mega_op(name, "npu")
    unreg_graph = getattr(tp.accelerator, "unregister_graph_backend", None)
    if callable(unreg_graph):
        unreg_graph("npu")
    from tensorplay.nn import cache as _cache_mod

    unreg_vmm = getattr(_cache_mod, "unregister_vmm_backend", None)
    if callable(unreg_vmm):
        unreg_vmm("npu")
