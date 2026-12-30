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
import os
import sys
import threading
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

__all__ = [
    "NPU_MEGA_OPS",
    "chunk_gated_delta_rule_npu",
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


def _npu_fused_add_rms_norm(
    x: tp.Tensor,
    residual: tp.Tensor,
    weight: tp.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Single-kernel CANN ``aclnnAddRmsNorm`` eliminating extra residual HBM round-trip."""
    if (
        weight is not None
        and _is_npu_tensor(x)
        and _is_npu_tensor(residual)
        and _is_npu_tensor(weight)
        and x.dtype == residual.dtype
        and x.dtype == weight.dtype
        and x.shape == residual.shape
    ):
        npu_ns = getattr(getattr(tp, "ops", None), "npu", None)
        add_rms = getattr(npu_ns, "add_rms_norm", None) if npu_ns is not None else None
        if callable(add_rms):
            try:
                y, _rstd, xout = add_rms(x, residual, weight, float(eps))
                return y, xout
            except Exception:
                pass
    updated = x + residual
    return _npu_rms_norm(updated, weight=weight, eps=eps), updated


def _npu_fused_rope(
    query: tp.Tensor,
    key: tp.Tensor,
    cos: tp.Tensor,
    sin: tp.Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
) -> tuple[tp.Tensor, tp.Tensor]:
    from tensorplay.ops.mega import _default_fused_rope, _prepare_neox_cos_sin

    if not interleaved:
        if (
            _is_npu_tensor(query)
            and _is_npu_tensor(key)
            and query.dim() == 4
            and key.dim() == 4
            and query.shape[0] == key.shape[0]
            and query.shape[2] == key.shape[2]
            and query.shape[3] == key.shape[3]
            and query.dtype == key.dtype
        ):
            prepared = _prepare_neox_cos_sin(query, cos, sin, position_offset)
            if prepared is not None:
                c3, s3 = prepared
                try:
                    return (
                        tp._C._fused_rope_neox(query, c3, s3),
                        tp._C._fused_rope_neox(key, c3, s3),
                    )
                except Exception:
                    pass
    elif (
        _is_npu_tensor(query)
        and cos.dim() in (1, 2)
        and int(cos.shape[-1]) * 2 == int(query.shape[-1])
    ):
        try:
            return tp.fused_rope(query, key, cos, sin, position_offset)
        except Exception:
            pass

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
    """SwiftGMM-style shape-aware grouped matmul for Ascend NPU.

    Uses the shared Layer 0 ``GroupedMMTilingCache`` to route low-token decode
    regimes (memory-bandwidth bound) to compact per-active-expert GEMV/mm
    dispatch while routing dense prefill/training regimes to native
    ``aclnnGroupedMatmulV5`` (``tp.grouped_mm``).
    """
    from tensorplay.ops.mega import (
        _compact_grouped_gemv_mm,
        _default_grouped_mm,
        grouped_mm_tiling_cache,
    )

    if isinstance(mat2, _NpuFractalNzExpertWeight) and _is_npu_tensor(input):
        from . import distributed as _dist

        x_in = input if input.is_contiguous() else input.contiguous()
        m_rows = int(x_in.shape[0])
        if m_rows == 0:
            return tp.empty((0, mat2.out_features), dtype=x_in.dtype, device=x_in.device)
        if x_in.dtype == mat2.dtype and int(x_in.shape[-1]) == mat2.in_features:
            gl = (
                offs
                if offs.dtype == tp.int64 and offs.is_contiguous()
                else offs.to(tp.int64).contiguous()
            )
            out = tp.empty((m_rows, mat2.out_features), dtype=x_in.dtype, device=x_in.device)
            lib = _dist._bindings()
            rc = int(
                lib.tp_npu_grouped_mm_nz(
                    _dist._handle(x_in),
                    m_rows,
                    mat2.in_features,
                    _dist._handle(mat2.nz),
                    mat2.num_experts,
                    mat2.out_features,
                    _dist._handle(gl),
                    int(gl.shape[0]),
                    mat2.dtype_code,
                    _dist._handle(out),
                    mat2.device_index,
                )
            )
            if rc == 0:
                return out

    if offs is None:
        return tp.matmul(input, mat2)

    num_experts = int(mat2.shape[0]) if mat2.dim() >= 3 else int(offs.shape[0])
    total_tokens = int(input.shape[0]) if input.dim() >= 2 else 0
    k_dim = int(input.shape[-1]) if input.dim() >= 1 else 0
    n_dim = int(mat2.shape[-1]) if mat2.dim() >= 1 else 0
    plan = grouped_mm_tiling_cache().select_plan(
        "npu", num_experts, total_tokens, k_dim, n_dim, input.dtype
    )
    if plan["mode"] == "empty":
        return tp.empty((0, n_dim), dtype=input.dtype, device=input.device)

    # Real Ascend A3 benchmarks show native aclnnGroupedMatmulV5 skips empty
    # experts in device microcode (~0.077 ms vs 0.95 ms Python loop), so prefer
    # native tp.grouped_mm first and fall back to compact GEMV only when native
    # fails or TP_NPU_SWIFTGMM_COMPACT_LOOP=1 is explicitly requested.
    if (
        plan["mode"] == "gemv"
        and os.environ.get("TP_NPU_SWIFTGMM_COMPACT_LOOP", "0") == "1"
        and not _is_capturing()
    ):
        return _compact_grouped_gemv_mm(input, mat2, offs)

    try:
        return tp.grouped_mm(input, mat2, offs)
    except Exception:
        pass

    return _default_grouped_mm(input, mat2, offs)


def _npu_grouped_sparse_attention(
    query: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    selected_pages: tp.Tensor,
    page_mask: tp.Tensor | None = None,
    *,
    scale: float | None = None,
    group_size: int = 8,
) -> tp.Tensor:
    """Grouped SFA on Ascend NPU: deduplicates KV pages per query group for MTE2 coalescing."""
    from tensorplay.ops.mega import _default_grouped_sparse_attention

    npu_group = int(os.environ.get("TP_NPU_GROUPED_SFA_GROUP_SIZE", str(group_size)))
    return _default_grouped_sparse_attention(
        query,
        key_cache,
        value_cache,
        selected_pages,
        page_mask,
        scale=scale,
        group_size=max(1, npu_group),
    )


_ASCENDC_LIB: Any = False
_ASCENDC_LOCK = threading.Lock()


def _get_ascendc_lib() -> Any:
    """Lazily load ``libtp_ascendc.so`` if built alongside ``tensorplay_npu``."""
    global _ASCENDC_LIB
    if _ASCENDC_LIB is not False:
        return _ASCENDC_LIB
    with _ASCENDC_LOCK:
        if _ASCENDC_LIB is not False:
            return _ASCENDC_LIB
        candidates: list[str] = []
        env_path = os.environ.get("TENSORPLAY_NPU_ASCENDC_LIB", "").strip()
        if env_path:
            candidates.append(env_path)
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        candidates.append(os.path.join(pkg_dir, "lib", "libtp_ascendc.so"))
        candidates.append("libtp_ascendc.so")
        loaded = None
        for path in candidates:
            if path != "libtp_ascendc.so" and not os.path.isfile(path):
                continue
            try:
                lib = ctypes.CDLL(path)
                for fn_name in (
                    "tp_mhc_residual_fused_launch",
                    "tp_mhc_residual_bf16_fused_launch",
                    "tp_chunked_fused_ce_online_launch",
                ):
                    fn = getattr(lib, fn_name, None)
                    if fn is not None:
                        fn.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_uint,
                            ctypes.c_uint,
                            ctypes.c_uint,
                        ]
                        fn.restype = ctypes.c_int
                rope_fn = getattr(lib, "tp_rope_kv_cache_bf16_launch", None)
                if rope_fn is not None:
                    rope_fn.argtypes = [
                        ctypes.c_void_p,  # stream
                        ctypes.c_void_p,  # q_in
                        ctypes.c_void_p,  # k_in
                        ctypes.c_void_p,  # v_in
                        ctypes.c_void_p,  # positions
                        ctypes.c_void_p,  # slot_mapping
                        ctypes.c_void_p,  # cos_cache
                        ctypes.c_void_p,  # sin_cache
                        ctypes.c_void_p,  # active
                        ctypes.c_void_p,  # k_cache
                        ctypes.c_void_p,  # v_cache
                        ctypes.c_void_p,  # q_out
                        ctypes.c_uint,    # tokens
                        ctypes.c_uint,    # num_q_heads
                        ctypes.c_uint,    # num_kv_heads
                        ctypes.c_uint,    # head_dim
                        ctypes.c_uint,    # q_row_stride
                        ctypes.c_uint,    # k_row_stride
                        ctypes.c_uint,    # v_row_stride
                        ctypes.c_uint,    # has_active
                    ]
                    rope_fn.restype = ctypes.c_int
                loaded = lib
                break
            except OSError:
                continue
        _ASCENDC_LIB = loaded
        return loaded


def _current_npu_stream_ptr(dev_idx: int) -> int:
    try:
        from . import runtime

        st = runtime.current_stream(dev_idx)
        return int(getattr(st, "npu_stream", getattr(st, "_handle", 0)))
    except Exception:
        return 0


def _npu_mhc_residual(
    streams: tp.Tensor,
    branch_out: tp.Tensor,
    h_res: tp.Tensor,
    h_post: tp.Tensor,
    *,
    sinkhorn_iters: int = 0,
    eps: float = 1e-6,
) -> tp.Tensor:
    """mHC multi-branch residual update on Ascend NPU.

    Uses the 48-core UB-cached AscendC fused kernel (``libtp_ascendc.so``) for
    FP32 and BF16 no-grad / inference passes (2x+ faster than composite ops),
    and transparently falls back to differentiable Layer 0 ``_default_mhc_residual``
    during autograd training or when ``libtp_ascendc.so`` is absent.
    """
    from tensorplay.ops.mega import _default_mhc_residual, _sinkhorn_knopp

    if (
        _is_npu_tensor(streams)
        and _is_npu_tensor(branch_out)
        and _is_npu_tensor(h_res)
        and _is_npu_tensor(h_post)
        and streams.dtype in (tp.float32, tp.bfloat16)
        and branch_out.dtype == streams.dtype
        and streams.dim() >= 2
        and h_res.dim() == 2
        and h_post.dim() == 1
        and not tp.is_grad_enabled()
        and not streams.requires_grad
        and not branch_out.requires_grad
        and not h_res.requires_grad
        and not h_post.requires_grad
        and os.environ.get("TP_NPU_ASCENDC_MHC", "1") != "0"
    ):
        lib = _get_ascendc_lib()
        fn_name = (
            "tp_mhc_residual_bf16_fused_launch"
            if streams.dtype == tp.bfloat16
            else "tp_mhc_residual_fused_launch"
        )
        launch_fn = getattr(lib, fn_name, None) if lib is not None else None
        if launch_fn is not None:
            orig_shape = tuple(streams.shape)
            num_streams = int(orig_shape[-2])
            hidden = int(orig_shape[-1])
            tokens = int(streams.numel()) // max(num_streams * hidden, 1)
            if tokens > 0 and num_streams > 0 and hidden > 0 and int(h_res.shape[0]) == num_streams:
                s_c = streams.reshape(tokens, num_streams, hidden).contiguous()
                b_c = branch_out.reshape(tokens, hidden).contiguous()
                hr_c = (
                    _sinkhorn_knopp(h_res, sinkhorn_iters, eps=eps).contiguous()
                    if sinkhorn_iters > 0
                    else h_res.to(tp.float32).contiguous()
                )
                hp_c = h_post.to(tp.float32).contiguous()
                out_c = tp.empty_like(s_c)
                stream_ptr = _current_npu_stream_ptr(_npu_dev_index(streams))
                if stream_ptr != 0:
                    rc = int(
                        launch_fn(
                            ctypes.c_void_p(stream_ptr),
                            ctypes.c_void_p(s_c.data_ptr()),
                            ctypes.c_void_p(b_c.data_ptr()),
                            ctypes.c_void_p(hr_c.data_ptr()),
                            ctypes.c_void_p(hp_c.data_ptr()),
                            ctypes.c_void_p(out_c.data_ptr()),
                            tokens,
                            num_streams,
                            hidden,
                        )
                    )
                    if rc == 0:
                        return out_c.reshape(orig_shape)

    return _default_mhc_residual(
        streams,
        branch_out,
        h_res,
        h_post,
        sinkhorn_iters=sinkhorn_iters,
        eps=eps,
    )


_FIA_V5_CACHE: tuple[Any, bool] | None = None


def _get_fia_v5_lib() -> Any | None:
    global _FIA_V5_CACHE
    if _FIA_V5_CACHE is not None:
        lib, ok = _FIA_V5_CACHE
        return lib if ok else None
    from . import distributed as _dist

    lib = _dist._bindings()
    ok = bool(lib.tp_npu_paged_attention_fia_v5_available() != 0)
    _FIA_V5_CACHE = (lib, ok)
    return lib if ok else None


def _npu_rope_and_cache_write(
    query: tp.Tensor,
    key: tp.Tensor,
    value: tp.Tensor,
    positions: tp.Tensor,
    slot_mapping: tp.Tensor,
    cos_cache: tp.Tensor,
    sin_cache: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    active: tp.Tensor | None = None,
) -> tp.Tensor:
    """Single-kernel 48-core AscendC NeoX RoPE + paged KV cache scatter."""
    if (
        _is_npu_tensor(query)
        and _is_npu_tensor(key)
        and _is_npu_tensor(value)
        and query.dtype == tp.bfloat16
        and key.dtype == tp.bfloat16
        and value.dtype == tp.bfloat16
        and key_cache.dtype == tp.bfloat16
        and value_cache.dtype == tp.bfloat16
        and cos_cache.dtype == tp.float32
        and sin_cache.dtype == tp.float32
        and query.dim() == 3
        and key.dim() == 3
        and value.dim() == 3
        and key_cache.is_contiguous()
        and value_cache.is_contiguous()
        and os.environ.get("TP_NPU_ASCENDC_ROPE_KV", "1") != "0"
    ):
        tokens, num_q_heads, head_dim = (int(d) for d in query.shape)
        num_kv_heads = int(key.shape[1])
        if (
            tokens > 0
            and head_dim > 0
            and head_dim <= 512
            and (head_dim % 32) == 0
            and int(key.shape[0]) == tokens
            and int(value.shape[0]) == tokens
            and int(key.shape[2]) == head_dim
            and int(value.shape[1]) == num_kv_heads
            and int(value.shape[2]) == head_dim
            and int(cos_cache.shape[-1]) == head_dim // 2
            and int(sin_cache.shape[-1]) == head_dim // 2
        ):
            lib = _get_ascendc_lib()
            launch_fn = (
                getattr(lib, "tp_rope_kv_cache_bf16_launch", None)
                if lib is not None
                else None
            )
            if launch_fn is not None:
                # Accept strided fused-QKV slices directly without contiguous copies
                # whenever each token row's [H, D] block is contiguous.
                def _row_view(t: tp.Tensor, h: int) -> tuple[tp.Tensor, int]:
                    st = t.stride()
                    if st[2] == 1 and (h == 1 or st[1] == head_dim) and (tokens == 1 or (st[0] % 16) == 0):
                        return t, int(st[0])
                    tc = t.contiguous()
                    return tc, h * head_dim

                q_in, q_stride = _row_view(query, num_q_heads)
                k_in, k_stride = _row_view(key, num_kv_heads)
                v_in, v_stride = _row_view(value, num_kv_heads)
                pos_c = (
                    positions
                    if positions.dtype == tp.int64 and positions.is_contiguous()
                    else positions.to(tp.int64).contiguous()
                )
                slot_c = (
                    slot_mapping
                    if slot_mapping.dtype == tp.int64 and slot_mapping.is_contiguous()
                    else slot_mapping.to(tp.int64).contiguous()
                )
                cos_c = cos_cache if cos_cache.is_contiguous() else cos_cache.contiguous()
                sin_c = sin_cache if sin_cache.is_contiguous() else sin_cache.contiguous()
                has_active = 0
                act_ptr = 0
                act_c = None
                if active is not None:
                    act_c = (
                        active
                        if active.dtype in (tp.bool, tp.uint8) and active.is_contiguous()
                        else active.to(tp.uint8).contiguous()
                    )
                    has_active = 1
                    act_ptr = act_c.data_ptr()

                q_out = tp.empty((tokens, num_q_heads, head_dim), dtype=tp.bfloat16, device=query.device)
                stream_ptr = _current_npu_stream_ptr(_npu_dev_index(query))
                if stream_ptr != 0:
                    rc = int(
                        launch_fn(
                            ctypes.c_void_p(stream_ptr),
                            ctypes.c_void_p(q_in.data_ptr()),
                            ctypes.c_void_p(k_in.data_ptr()),
                            ctypes.c_void_p(v_in.data_ptr()),
                            ctypes.c_void_p(pos_c.data_ptr()),
                            ctypes.c_void_p(slot_c.data_ptr()),
                            ctypes.c_void_p(cos_c.data_ptr()),
                            ctypes.c_void_p(sin_c.data_ptr()),
                            ctypes.c_void_p(act_ptr),
                            ctypes.c_void_p(key_cache.data_ptr()),
                            ctypes.c_void_p(value_cache.data_ptr()),
                            ctypes.c_void_p(q_out.data_ptr()),
                            tokens,
                            num_q_heads,
                            num_kv_heads,
                            head_dim,
                            q_stride,
                            k_stride,
                            v_stride,
                            has_active,
                        )
                    )
                    if rc == 0:
                        return q_out

    from tensorplay.ops.mega import _default_rope_and_cache_write

    return _default_rope_and_cache_write(
        query,
        key,
        value,
        positions,
        slot_mapping,
        cos_cache,
        sin_cache,
        key_cache,
        value_cache,
        active,
    )


class _NpuFractalNzWeight:
    """Pre-packed FRACTAL_NZ [N/16, K/16, 16, 16] weight for direct Cube aclnnMm."""

    __slots__ = ("nz", "out_features", "in_features", "dtype_code", "device_index", "dtype")

    def __init__(self, weight: tp.Tensor) -> None:
        from . import distributed as _dist

        n, k = int(weight.shape[0]), int(weight.shape[1])
        # Direct [N, K] -> [N/16, K/16, 16_k, 16_n] FRACTAL_NZ of W^T [K, N].
        self.nz = (
            weight.detach()
            .view(n // 16, 16, k // 16, 16)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        self.out_features = n
        self.in_features = k
        self.dtype = weight.dtype
        self.dtype_code = _dist._dtype_code(self.nz)
        self.device_index = _npu_dev_index(self.nz)


class _NpuFractalNzExpertWeight:
    """Pre-packed 3-D FRACTAL_NZ [E, N/16, K/16, 16, 16] MoE expert weight."""

    __slots__ = (
        "nz",
        "num_experts",
        "in_features",
        "out_features",
        "shape",
        "dtype",
        "dtype_code",
        "device_index",
    )

    def __init__(self, weight_enk: tp.Tensor) -> None:
        from . import distributed as _dist

        e, n, k = (int(d) for d in weight_enk.shape)
        # Direct [E, N, K] -> [E, N/16, K/16, 16_k, 16_n] FRACTAL_NZ of W^T [E, K, N].
        self.nz = (
            weight_enk.detach()
            .view(e, n // 16, 16, k // 16, 16)
            .permute(0, 1, 3, 4, 2)
            .contiguous()
        )
        self.num_experts = e
        self.in_features = k
        self.out_features = n
        self.shape = (e, k, n)
        self.dtype = weight_enk.dtype
        self.dtype_code = _dist._dtype_code(self.nz)
        self.device_index = _npu_dev_index(self.nz)


def _npu_pack_linear_weight(weight: tp.Tensor) -> Any:
    """Pack a 2-D [N, K] or 3-D MoE [E, N, K] BF16/FP16 weight into native FRACTAL_NZ."""
    if (
        _is_npu_tensor(weight)
        and weight.dtype in (tp.bfloat16, tp.float16)
        and os.environ.get("TP_NPU_FRACTAL_NZ", "1") != "0"
    ):
        if (
            weight.dim() == 2
            and int(weight.shape[0]) > 0
            and int(weight.shape[1]) > 0
            and (int(weight.shape[0]) % 16) == 0
            and (int(weight.shape[1]) % 16) == 0
            and int(weight.shape[0]) <= 65536
        ):
            return _NpuFractalNzWeight(weight)
        if (
            weight.dim() == 3
            and int(weight.shape[0]) > 0
            and int(weight.shape[1]) > 0
            and int(weight.shape[2]) > 0
            and (int(weight.shape[1]) % 16) == 0
            and (int(weight.shape[2]) % 16) == 0
        ):
            return _NpuFractalNzExpertWeight(weight)
    return weight


def _npu_packed_linear(
    input: tp.Tensor,
    packed_weight: Any,
    bias: tp.Tensor | None = None,
) -> tp.Tensor:
    if isinstance(packed_weight, _NpuFractalNzWeight) and _is_npu_tensor(input):
        from . import distributed as _dist

        x = input if input.is_contiguous() else input.contiguous()
        k = packed_weight.in_features
        n = packed_weight.out_features
        if x.dtype == packed_weight.dtype and int(x.shape[-1]) == k and x.numel() > 0:
            m = int(x.numel()) // k
            out_2d = tp.empty((m, n), dtype=x.dtype, device=x.device)
            lib = _dist._bindings()
            rc = int(
                lib.tp_npu_mm_nz(
                    _dist._handle(x),
                    m,
                    k,
                    _dist._handle(packed_weight.nz),
                    n,
                    packed_weight.dtype_code,
                    _dist._handle(out_2d),
                    packed_weight.device_index,
                )
            )
            if rc == 0:
                out = out_2d if x.dim() == 2 else out_2d.view(*x.shape[:-1], n)
                return out if bias is None else out + bias
    return F.linear(input, packed_weight, bias)


def _try_paged_attention_fia_v5(
    q4: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    block_table: tp.Tensor,
    seqused_k: tp.Tensor,
    *,
    attn_scale: float,
    causal: bool,
    input_layout: bytes = b"BNSD",
    seqused_k_host: Any = None,
) -> tp.Tensor | None:
    if input_layout == b"BSND":
        batch, q_len, num_heads, head_dim = (int(d) for d in q4.shape)
    else:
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
    ):
        return None
    lib = _get_fia_v5_lib()
    if lib is None:
        return None

    if seqused_k_host is not None:
        seq_kv_vals = [int(v) for v in seqused_k_host]
    else:
        if _is_capturing():
            return None
        seq_kv_vals = [int(v) for v in seqused_k.to("cpu").reshape(-1).tolist()]
    if len(seq_kv_vals) != batch or any(v <= 0 for v in seq_kv_vals):
        return None

    from . import distributed as _dist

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
        0, input_layout,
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
    seqused_k_host: Any = None,
) -> tp.Tensor:
    """Single-kernel CANN 9.2 FIA V5 paged attention with zero-sync vectorized fallback."""
    squeeze_q = query.dim() == 3
    # Decode fast path (3-D [B, H, D] -> zero-copy BSND [B, 1, H, D])
    if softcap == 0.0 and window_size == (-1, -1):
        if squeeze_q:
            head_dim = int(query.shape[2])
            attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
            fia_out = _try_paged_attention_fia_v5(
                query.unsqueeze(1),
                key_cache,
                value_cache,
                block_table,
                seqused_k,
                attn_scale=attn_scale,
                causal=causal,
                input_layout=b"BSND",
                seqused_k_host=seqused_k_host,
            )
            if fia_out is not None:
                return fia_out.squeeze(1)
        else:
            head_dim = int(query.shape[3])
            attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
            fia_out = _try_paged_attention_fia_v5(
                query,
                key_cache,
                value_cache,
                block_table,
                seqused_k,
                attn_scale=attn_scale,
                causal=causal,
                input_layout=b"BNSD",
                seqused_k_host=seqused_k_host,
            )
            if fia_out is not None:
                return fia_out

    q4 = query.unsqueeze(2) if squeeze_q else query
    batch, num_heads, q_len, head_dim = (int(d) for d in q4.shape)
    block_size = int(key_cache.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    v_dim = int(value_cache.shape[3])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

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


def _npu_offset_rms_norm(
    x: tp.Tensor,
    weight: tp.Tensor,
    eps: float = 1e-6,
) -> tp.Tensor:
    """Single-kernel CANN ``aclnnGemmaRmsNorm`` (``rms_norm(x) * (1 + weight)``)."""
    if (
        _is_npu_tensor(x)
        and _is_npu_tensor(weight)
        and x.dtype in (tp.float16, tp.bfloat16, tp.float32)
        and weight.dtype == x.dtype
        and weight.dim() == 1
        and int(weight.shape[0]) == int(x.shape[-1])
        and x.numel() > 0
    ):
        from . import distributed as _dist

        x_in = x if x.is_contiguous() else x.contiguous()
        w_in = weight if weight.is_contiguous() else weight.contiguous()
        y_out = tp.empty_like(x_in)
        rstd_shape = tuple(x_in.shape[:-1]) + (1,)
        rstd_out = tp.empty(rstd_shape, dtype=tp.float32, device=x_in.device)
        lib = _dist._bindings()
        rc = int(
            lib.tp_npu_gemma_rms_norm(
                _dist._handle(x_in), _dist._i64_array(x_in.shape), _dist._i64_array(x_in.stride()), x_in.dim(), _dist._dtype_code(x_in),
                _dist._handle(w_in), _dist._i64_array(w_in.shape), _dist._i64_array(w_in.stride()), w_in.dim(),
                float(eps),
                _dist._handle(y_out), _dist._i64_array(y_out.shape), _dist._i64_array(y_out.stride()), y_out.dim(),
                _dist._handle(rstd_out), _dist._i64_array(rstd_out.shape), _dist._i64_array(rstd_out.stride()), rstd_out.dim(),
                _npu_dev_index(x_in),
            )
        )
        if rc == 0:
            return y_out
    return tp.rms_norm(x, (int(x.shape[-1]),), weight=weight + 1.0, eps=eps)


def _npu_clipped_swiglu(
    x: tp.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    interleaved: bool = False,
) -> tp.Tensor:
    """Single-kernel CANN ``aclnnClippedSwiglu``."""
    if (
        _is_npu_tensor(x)
        and x.dtype in (tp.float16, tp.bfloat16, tp.float32)
        and x.dim() >= 1
        and (int(x.shape[-1]) % 2) == 0
        and x.numel() > 0
    ):
        from . import distributed as _dist

        x_in = x if x.is_contiguous() else x.contiguous()
        out_shape = tuple(x_in.shape[:-1]) + (int(x_in.shape[-1]) // 2,)
        out = tp.empty(out_shape, dtype=x_in.dtype, device=x_in.device)
        lib = _dist._bindings()
        rc = int(
            lib.tp_npu_clipped_swiglu(
                _dist._handle(x_in), _dist._i64_array(x_in.shape), _dist._i64_array(x_in.stride()), x_in.dim(), _dist._dtype_code(x_in),
                -1, float(alpha), float(limit), float(bias), 1 if interleaved else 0,
                _dist._handle(out), _dist._i64_array(out.shape), _dist._i64_array(out.stride()), out.dim(),
                _npu_dev_index(x_in),
            )
        )
        if rc == 0:
            return out
    from tensorplay.ops.mega import _default_clipped_swiglu

    return _default_clipped_swiglu(
        x, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved
    )


def _npu_moe_gating_topk_softmax(
    router_logits: tp.Tensor,
    top_k: int,
    *,
    renorm: bool = True,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Single-kernel CANN ``aclnnMoeGatingTopKSoftmaxV2``."""
    if (
        _is_npu_tensor(router_logits)
        and router_logits.dim() == 2
        and router_logits.dtype in (tp.float16, tp.bfloat16, tp.float32)
        and router_logits.numel() > 0
        and 0 < int(top_k) <= int(router_logits.shape[-1])
    ):
        from . import distributed as _dist

        x_in = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
        t_len = int(x_in.shape[0])
        k = int(top_k)
        y_out = tp.empty((t_len, k), dtype=x_in.dtype, device=x_in.device)
        idx_out = tp.empty((t_len, k), dtype=tp.int32, device=x_in.device)
        lib = _dist._bindings()
        rc = int(
            lib.tp_npu_moe_gating_topk_softmax(
                _dist._handle(x_in), _dist._i64_array(x_in.shape), _dist._i64_array(x_in.stride()), x_in.dim(), _dist._dtype_code(x_in),
                k, 1 if renorm else 0,
                _dist._handle(y_out), _dist._i64_array(y_out.shape), _dist._i64_array(y_out.stride()), y_out.dim(),
                _dist._handle(idx_out), _dist._i64_array(idx_out.shape), _dist._i64_array(idx_out.stride()), idx_out.dim(),
                _npu_dev_index(x_in),
            )
        )
        if rc == 0:
            return y_out, idx_out
    from tensorplay.ops.mega import _default_moe_gating_topk_softmax

    return _default_moe_gating_topk_softmax(router_logits, top_k, renorm=renorm)


def _npu_moe_init_routing(
    hidden: tp.Tensor,
    topk_ids: tp.Tensor,
    num_experts: int,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Single-kernel CANN ``aclnnMoeInitRoutingV2`` (token permute + cumsum group_list)."""
    if (
        _is_npu_tensor(hidden)
        and _is_npu_tensor(topk_ids)
        and hidden.dim() == 2
        and topk_ids.dim() == 2
        and hidden.dtype in (tp.float16, tp.bfloat16, tp.float32)
        and int(hidden.shape[0]) == int(topk_ids.shape[0])
        and hidden.numel() > 0
    ):
        from . import distributed as _dist

        x_in = hidden if hidden.is_contiguous() else hidden.contiguous()
        idx_in = (
            topk_ids
            if topk_ids.dtype == tp.int32 and topk_ids.is_contiguous()
            else topk_ids.to(tp.int32).contiguous()
        )
        t_len, h_dim = int(x_in.shape[0]), int(x_in.shape[1])
        top_k = int(idx_in.shape[1])
        route_count = t_len * top_k
        e_num = int(num_experts)
        exp_x = tp.empty((route_count, h_dim), dtype=x_in.dtype, device=x_in.device)
        row_idx = tp.empty((route_count,), dtype=tp.int32, device=x_in.device)
        counts = tp.empty((e_num,), dtype=tp.int32, device=x_in.device)
        lib = _dist._bindings()
        rc = int(
            lib.tp_npu_moe_init_routing_v2(
                _dist._handle(x_in), _dist._i64_array(x_in.shape), _dist._i64_array(x_in.stride()), x_in.dim(), _dist._dtype_code(x_in),
                _dist._handle(idx_in), _dist._i64_array(idx_in.shape), _dist._i64_array(idx_in.stride()), idx_in.dim(),
                route_count, 0, e_num, 0, 1,  # drop_pad=0, flag=1 (cumsum)
                _dist._handle(exp_x), _dist._i64_array(exp_x.shape), _dist._i64_array(exp_x.stride()), exp_x.dim(),
                _dist._handle(row_idx), _dist._i64_array(row_idx.shape), _dist._i64_array(row_idx.stride()), row_idx.dim(),
                _dist._handle(counts), _dist._i64_array(counts.shape), _dist._i64_array(counts.stride()), counts.dim(),
                _npu_dev_index(x_in),
            )
        )
        if rc == 0:
            return exp_x, row_idx, counts
    from tensorplay.ops.mega import _default_moe_init_routing

    return _default_moe_init_routing(hidden, topk_ids, num_experts)


def _npu_moe_finalize_routing(
    expanded_x: tp.Tensor,
    expanded_row_idx: tp.Tensor,
    topk_weights: tp.Tensor,
    topk_ids: tp.Tensor,
    *,
    skip1: tp.Tensor | None = None,
) -> tp.Tensor:
    """Single-kernel CANN ``aclnnMoeFinalizeRoutingV2`` (unpermute + weighted combine)."""
    if (
        _is_npu_tensor(expanded_x)
        and _is_npu_tensor(expanded_row_idx)
        and _is_npu_tensor(topk_weights)
        and _is_npu_tensor(topk_ids)
        and expanded_x.dim() == 2
        and expanded_x.dtype in (tp.float16, tp.bfloat16, tp.float32)
        and expanded_x.numel() > 0
    ):
        from . import distributed as _dist

        ex_in = expanded_x if expanded_x.is_contiguous() else expanded_x.contiguous()
        ridx = (
            expanded_row_idx
            if expanded_row_idx.dtype == tp.int32 and expanded_row_idx.is_contiguous()
            else expanded_row_idx.to(tp.int32).contiguous()
        )
        sc_in = (
            topk_weights
            if topk_weights.dtype == tp.float32 and topk_weights.is_contiguous()
            else topk_weights.to(tp.float32).contiguous()
        )
        eidx = (
            topk_ids
            if topk_ids.dtype == tp.int32 and topk_ids.is_contiguous()
            else topk_ids.to(tp.int32).contiguous()
        )
        t_len = int(sc_in.shape[0])
        h_dim = int(ex_in.shape[1])
        out = tp.empty((t_len, h_dim), dtype=ex_in.dtype, device=ex_in.device)
        s1_ptr = None
        s1_sh = s1_st = None
        s1_ndim = 0
        if skip1 is not None and _is_npu_tensor(skip1):
            s1_c = skip1 if skip1.is_contiguous() and skip1.dtype == ex_in.dtype else skip1.to(ex_in.dtype).contiguous()
            s1_ptr = _dist._handle(s1_c)
            s1_sh, s1_st, s1_ndim = _dist._i64_array(s1_c.shape), _dist._i64_array(s1_c.stride()), s1_c.dim()
        lib = _dist._bindings()
        rc = int(
            lib.tp_npu_moe_finalize_routing_v2(
                _dist._handle(ex_in), _dist._i64_array(ex_in.shape), _dist._i64_array(ex_in.stride()), ex_in.dim(), _dist._dtype_code(ex_in),
                _dist._handle(ridx), _dist._i64_array(ridx.shape), _dist._i64_array(ridx.stride()), ridx.dim(),
                s1_ptr, s1_sh, s1_st, s1_ndim,
                _dist._handle(sc_in), _dist._i64_array(sc_in.shape), _dist._i64_array(sc_in.stride()), sc_in.dim(), _dist._dtype_code(sc_in),
                _dist._handle(eidx), _dist._i64_array(eidx.shape), _dist._i64_array(eidx.stride()), eidx.dim(),
                2,  # drop_pad_mode=2 matches MoeInitRoutingV2 expanded_row_idx
                _dist._handle(out), _dist._i64_array(out.shape), _dist._i64_array(out.stride()), out.dim(),
                _npu_dev_index(ex_in),
            )
        )
        if rc == 0:
            return out
    from tensorplay.ops.mega import _default_moe_finalize_routing

    return _default_moe_finalize_routing(
        expanded_x, expanded_row_idx, topk_weights, topk_ids, skip1=skip1
    )


def _npu_matmul_all_reduce(
    x: tp.Tensor,
    weight: tp.Tensor,
    *,
    bias: tp.Tensor | None = None,
    group_name: str = "",
    reduce_fn: Any = None,
) -> tp.Tensor:
    """MC2 hardware-overlapped ``aclnnMatmulAllReduce`` with transparent fallback."""
    if (
        group_name
        and _is_npu_tensor(x)
        and _is_npu_tensor(weight)
        and x.dtype in (tp.float16, tp.bfloat16)
        and weight.dtype == x.dtype
        and weight.dim() == 2
        and x.numel() > 0
    ):
        try:
            from . import distributed as _dist

            lib = _dist._bindings()
            if lib.tp_npu_matmul_all_reduce_available() == 1:
                x2d = x.reshape(-1, int(x.shape[-1]))
                x1_c = x2d if x2d.is_contiguous() else x2d.contiguous()
                # Accept either standard [N, K] weight or pre-transposed [K, N].
                if int(weight.shape[0]) == int(x1_c.shape[-1]) and int(weight.shape[1]) != int(x1_c.shape[-1]):
                    x2_c = weight if weight.is_contiguous() else weight.contiguous()
                    out_n = int(x2_c.shape[1])
                else:
                    x2_c = weight.t().contiguous()
                    out_n = int(weight.shape[0])
                out2d = tp.empty((int(x1_c.shape[0]), out_n), dtype=x1_c.dtype, device=x1_c.device)
                b_ptr = ctypes.c_void_p(0)
                b_sh = b_st = None
                b_nd = 0
                if bias is not None:
                    b_c = bias if bias.is_contiguous() else bias.contiguous()
                    b_ptr = _dist._handle(b_c)
                    b_sh, b_st, b_nd = _dist._i64_array(b_c.shape), _dist._i64_array(b_c.stride()), int(b_c.dim())
                rc = int(
                    lib.tp_npu_matmul_all_reduce(
                        _dist._handle(x1_c), _dist._i64_array(x1_c.shape), _dist._i64_array(x1_c.stride()), int(x1_c.dim()), _dist._dtype_code(x1_c),
                        _dist._handle(x2_c), _dist._i64_array(x2_c.shape), _dist._i64_array(x2_c.stride()), int(x2_c.dim()),
                        b_ptr, b_sh, b_st, b_nd,
                        _dist._handle(out2d), _dist._i64_array(out2d.shape), _dist._i64_array(out2d.stride()), int(out2d.dim()),
                        group_name.encode("utf-8"),
                        b"sum",
                        0,
                        1,
                        _npu_dev_index(x1_c),
                    )
                )
                if rc == 0:
                    return out2d if x.dim() == 2 else out2d.view(*x.shape[:-1], out_n)
        except Exception:
            pass
    from tensorplay.ops.mega import _default_matmul_all_reduce

    return _default_matmul_all_reduce(
        x, weight, bias=bias, group_name=group_name, reduce_fn=reduce_fn
    )


def _npu_fused_qkv_norm_rope_cache_write(
    qkv: tp.Tensor,
    q_norm_weight: tp.Tensor,
    k_norm_weight: tp.Tensor,
    eps: float,
    positions: tp.Tensor,
    slot_mapping: tp.Tensor,
    cos_cache: tp.Tensor,
    sin_cache: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    active: tp.Tensor | None = None,
    *,
    num_query_heads: int,
    num_kv_heads: int,
) -> tp.Tensor:
    """Single-kernel CANN ``aclnnQkvRmsNormRopeCache`` with AscendC RoPE+KV fallback."""
    head_dim = int(q_norm_weight.numel())
    q_size = num_query_heads * head_dim
    kv_size = num_kv_heads * head_dim
    if (
        _is_npu_tensor(qkv)
        and active is None
        and qkv.dtype in (tp.float16, tp.bfloat16)
        and q_norm_weight.dtype == qkv.dtype
        and k_norm_weight.dtype == qkv.dtype
        and key_cache.dtype == qkv.dtype
        and value_cache.dtype == qkv.dtype
        and qkv.dim() == 2
        and int(qkv.shape[-1]) == q_size + 2 * kv_size
        and qkv.numel() > 0
        and os.environ.get("TP_NPU_QKV_NORM_ROPE_CACHE", "1") != "0"
    ):
        from . import distributed as _dist

        t_len = int(qkv.shape[0])
        qkv_in = qkv.view(t_len, 1, q_size + 2 * kv_size).contiguous()
        pos_i64 = positions if positions.dtype == tp.int64 else positions.long()
        cos_h = cos_cache.index_select(0, pos_i64).to(qkv.dtype)
        sin_h = sin_cache.index_select(0, pos_i64).to(qkv.dtype)
        cos_f = tp.cat((cos_h, cos_h), dim=-1).view(t_len, 1, 1, head_dim).contiguous()
        sin_f = tp.cat((sin_h, sin_h), dim=-1).view(t_len, 1, 1, head_dim).contiguous()
        idx_i64 = (
            slot_mapping
            if slot_mapping.dtype == tp.int64 and slot_mapping.is_contiguous()
            else slot_mapping.to(tp.int64).contiguous()
        )
        q_out = tp.empty((t_len, 1, num_query_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
        qg_c = q_norm_weight if q_norm_weight.is_contiguous() else q_norm_weight.contiguous()
        kg_c = k_norm_weight if k_norm_weight.is_contiguous() else k_norm_weight.contiguous()
        lib = _dist._bindings()
        rc = int(
            lib.tp_npu_qkv_rms_norm_rope_cache(
                _dist._handle(qkv_in), _dist._i64_array(qkv_in.shape), _dist._i64_array(qkv_in.stride()), qkv_in.dim(), _dist._dtype_code(qkv_in),
                _dist._handle(qg_c), _dist._i64_array(qg_c.shape), _dist._i64_array(qg_c.stride()), qg_c.dim(),
                _dist._handle(kg_c), _dist._i64_array(kg_c.shape), _dist._i64_array(kg_c.stride()), kg_c.dim(),
                _dist._handle(cos_f), _dist._i64_array(cos_f.shape), _dist._i64_array(cos_f.stride()), cos_f.dim(),
                _dist._handle(sin_f), _dist._i64_array(sin_f.shape), _dist._i64_array(sin_f.stride()), sin_f.dim(),
                _dist._handle(idx_i64), _dist._i64_array(idx_i64.shape), _dist._i64_array(idx_i64.stride()), idx_i64.dim(),
                _dist._handle(q_out), _dist._i64_array(q_out.shape), _dist._i64_array(q_out.stride()), q_out.dim(),
                _dist._handle(key_cache), _dist._i64_array(key_cache.shape), _dist._i64_array(key_cache.stride()), key_cache.dim(),
                _dist._handle(value_cache), _dist._i64_array(value_cache.shape), _dist._i64_array(value_cache.stride()), value_cache.dim(),
                q_size, kv_size, kv_size, num_query_heads, num_kv_heads,
                float(eps), _npu_dev_index(qkv_in),
            )
        )
        if rc == 0:
            return q_out.squeeze(1)

    # Fast fallback: CANN aclnnRmsNorm on Q & K + single-kernel AscendC RoPE+KV!
    q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
    q = _npu_rms_norm(q.view(-1, num_query_heads, head_dim), q_norm_weight, eps)
    k = _npu_rms_norm(k.view(-1, num_kv_heads, head_dim), k_norm_weight, eps)
    return _npu_rope_and_cache_write(
        q,
        k,
        v.view(-1, num_kv_heads, head_dim),
        positions,
        slot_mapping,
        cos_cache,
        sin_cache,
        key_cache,
        value_cache,
        active,
    )


def _npu_kv_rms_norm_rope_cache(
    kv: tp.Tensor,
    gamma: tp.Tensor,
    cos: tp.Tensor,
    sin: tp.Tensor,
    slot_mapping: tp.Tensor,
    k_rope_cache: tp.Tensor,
    ckv_cache: tp.Tensor,
    eps: float = 1e-6,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Single-kernel CANN ``aclnnKvRmsNormRopeCacheV2`` for MLA KV compression."""
    if (
        _is_npu_tensor(kv)
        and kv.dtype in (tp.float16, tp.bfloat16)
        and gamma.dtype == kv.dtype
        and kv.dim() == 4
        and kv.numel() > 0
    ):
        from . import distributed as _dist

        kv_in = kv if kv.is_contiguous() else kv.contiguous()
        g_in = gamma if gamma.is_contiguous() else gamma.contiguous()
        cos_in = cos.to(kv.dtype).contiguous()
        sin_in = sin.to(kv.dtype).contiguous()
        idx_in = (
            slot_mapping
            if slot_mapping.dtype == tp.int64 and slot_mapping.is_contiguous()
            else slot_mapping.to(tp.int64).contiguous()
        )
        kv_lora = int(g_in.numel())
        rope_dim = int(kv_in.shape[-1]) - kv_lora
        b, s, n = int(kv_in.shape[0]), int(kv_in.shape[1]), int(kv_in.shape[2])
        kro = tp.empty((b, s, n, rope_dim), dtype=kv_in.dtype, device=kv_in.device)
        ckvo = tp.empty((b, s, n, kv_lora), dtype=kv_in.dtype, device=kv_in.device)
        lib = _dist._bindings()
        rc = int(
            lib.tp_npu_kv_rms_norm_rope_cache_v2(
                _dist._handle(kv_in), _dist._i64_array(kv_in.shape), _dist._i64_array(kv_in.stride()), kv_in.dim(), _dist._dtype_code(kv_in),
                _dist._handle(g_in), _dist._i64_array(g_in.shape), _dist._i64_array(g_in.stride()), g_in.dim(),
                _dist._handle(cos_in), _dist._i64_array(cos_in.shape), _dist._i64_array(cos_in.stride()), cos_in.dim(),
                _dist._handle(sin_in), _dist._i64_array(sin_in.shape), _dist._i64_array(sin_in.stride()), sin_in.dim(),
                _dist._handle(idx_in), _dist._i64_array(idx_in.shape), _dist._i64_array(idx_in.stride()), idx_in.dim(),
                _dist._handle(k_rope_cache), _dist._i64_array(k_rope_cache.shape), _dist._i64_array(k_rope_cache.stride()), k_rope_cache.dim(),
                _dist._handle(ckv_cache), _dist._i64_array(ckv_cache.shape), _dist._i64_array(ckv_cache.stride()), ckv_cache.dim(),
                float(eps), 1,
                _dist._handle(kro), _dist._i64_array(kro.shape), _dist._i64_array(kro.stride()), kro.dim(),
                _dist._handle(ckvo), _dist._i64_array(ckvo.shape), _dist._i64_array(ckvo.stride()), ckvo.dim(),
                _npu_dev_index(kv_in),
            )
        )
        if rc == 0:
            return kro, ckvo
    from tensorplay.ops.mega import _default_kv_rms_norm_rope_cache

    return _default_kv_rms_norm_rope_cache(
        kv, gamma, cos, sin, slot_mapping, k_rope_cache, ckv_cache, eps
    )


def _npu_fused_add_rms_norm_dynamic_quant(
    x: tp.Tensor,
    residual: tp.Tensor,
    weight: tp.Tensor,
    eps: float = 1e-6,
    *,
    smooth_scale: tp.Tensor | None = None,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Single-kernel CANN ``aclnnAddRmsNormDynamicQuantV2`` for W8A8 serving."""
    if (
        _is_npu_tensor(x)
        and _is_npu_tensor(residual)
        and _is_npu_tensor(weight)
        and x.dtype in (tp.float16, tp.bfloat16)
        and residual.dtype == x.dtype
        and weight.dtype == x.dtype
        and x.shape == residual.shape
        and x.dim() >= 2
        and x.numel() > 0
    ):
        from . import distributed as _dist

        x1 = x if x.is_contiguous() else x.contiguous()
        x2 = residual if residual.is_contiguous() else residual.contiguous()
        g = weight if weight.is_contiguous() else weight.contiguous()
        sm_ptr = sm_sh = sm_st = None
        sm_nd = 0
        if smooth_scale is not None:
            sm_c = smooth_scale.to(x1.dtype).contiguous()
            sm_ptr = _dist._handle(sm_c)
            sm_sh, sm_st, sm_nd = _dist._i64_array(sm_c.shape), _dist._i64_array(sm_c.stride()), sm_c.dim()
        y1 = tp.empty(x1.shape, dtype=tp.int8, device=x1.device)
        x_out = tp.empty_like(x1)
        scale1 = tp.empty(tuple(x1.shape[:-1]), dtype=tp.float32, device=x1.device)
        lib = _dist._bindings()
        rc = int(
            lib.tp_npu_add_rms_norm_dynamic_quant_v2(
                _dist._handle(x1), _dist._i64_array(x1.shape), _dist._i64_array(x1.stride()), x1.dim(), _dist._dtype_code(x1),
                _dist._handle(x2), _dist._i64_array(x2.shape), _dist._i64_array(x2.stride()), x2.dim(),
                _dist._handle(g), _dist._i64_array(g.shape), _dist._i64_array(g.stride()), g.dim(),
                sm_ptr, sm_sh, sm_st, sm_nd,
                float(eps),
                _dist._handle(y1), _dist._i64_array(y1.shape), _dist._i64_array(y1.stride()), y1.dim(),
                _dist._handle(x_out), _dist._i64_array(x_out.shape), _dist._i64_array(x_out.stride()), x_out.dim(),
                _dist._handle(scale1), _dist._i64_array(scale1.shape), _dist._i64_array(scale1.stride()), scale1.dim(),
                _npu_dev_index(x1),
            )
        )
        if rc == 0:
            return y1, scale1, x_out
    from tensorplay.ops.mega import _default_fused_add_rms_norm_dynamic_quant

    return _default_fused_add_rms_norm_dynamic_quant(
        x, residual, weight, eps, smooth_scale=smooth_scale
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
        # Fast Path 1: Native CANN aclnnWeightQuantBatchMatmulV2 for INT8 [K, N] weights.
        if (
            qweight.dtype == tp.int8
            and qweight.dim() == 2
            and compute_dtype in (tp.float16, tp.bfloat16)
            and int(x.shape[-1]) == int(qweight.shape[0])
            and x.numel() > 0
        ):
            try:
                from . import distributed as _dist

                x2d = x.to(compute_dtype).reshape(-1, int(x.shape[-1])).contiguous()
                w_in = qweight if qweight.is_contiguous() else qweight.contiguous()
                n_out = int(w_in.shape[1])
                k_in = int(w_in.shape[0])
                aqs = scales.to(compute_dtype).contiguous()
                aqo_ptr = aqo_sh = aqo_st = None
                aqo_ndim = 0
                if zeros is not None:
                    aqo_c = zeros.to(compute_dtype).contiguous()
                    aqo_ptr = _dist._handle(aqo_c)
                    aqo_sh, aqo_st, aqo_ndim = _dist._i64_array(aqo_c.shape), _dist._i64_array(aqo_c.stride()), aqo_c.dim()
                b_ptr = b_sh = b_st = None
                b_ndim = b_dt = 0
                if bias is not None:
                    b_c = bias.to(compute_dtype).contiguous()
                    b_ptr = _dist._handle(b_c)
                    b_sh, b_st, b_ndim, b_dt = _dist._i64_array(b_c.shape), _dist._i64_array(b_c.stride()), b_c.dim(), _dist._dtype_code(b_c)
                out2d = tp.empty((int(x2d.shape[0]), n_out), dtype=compute_dtype, device=x2d.device)
                gs = int(group_size) if (aqs.dim() == 2 and int(aqs.shape[0]) == k_in // max(int(group_size), 1)) else 0
                lib = _dist._bindings()
                rc = int(
                    lib.tp_npu_weight_quant_matmul_v2(
                        _dist._handle(x2d), _dist._i64_array(x2d.shape), _dist._i64_array(x2d.stride()), x2d.dim(), _dist._dtype_code(x2d),
                        _dist._handle(w_in), _dist._i64_array(w_in.shape), _dist._i64_array(w_in.stride()), w_in.dim(), _dist._dtype_code(w_in),
                        _dist._handle(aqs), _dist._i64_array(aqs.shape), _dist._i64_array(aqs.stride()), aqs.dim(), _dist._dtype_code(aqs),
                        aqo_ptr, aqo_sh, aqo_st, aqo_ndim,
                        b_ptr, b_sh, b_st, b_ndim, b_dt,
                        gs,
                        _dist._handle(out2d), _dist._i64_array(out2d.shape), _dist._i64_array(out2d.stride()), out2d.dim(),
                        _npu_dev_index(x2d),
                    )
                )
                if rc == 0:
                    return out2d if x.dim() == 2 else out2d.view(*x.shape[:-1], n_out)
            except Exception:
                pass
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
    vocab_chunk: int | None = None,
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

    from tensorplay.ops.mega import _chunked_linear_cross_entropy, _default_fused_ce

    # On Ascend Cube/Vector separated architecture, stream huge vocabularies
    # in chunks when explicitly requested or when full logits would exceed ~2 GB
    # FP32 (>= 512M elements, e.g. N>=2048 x V=248320), trading one extra Cube
    # recompute pass for 4x-8x lower peak HBM without slowing small-batch runs.
    if linear_weight is not None and weight is None:
        vocab_size = int(linear_weight.shape[0])
        n_rows = int(input_or_logits.numel()) // max(int(input_or_logits.shape[-1]), 1)
        env_chunk = os.environ.get("TP_NPU_FUSED_CE_VOCAB_CHUNK", "")
        chunk_sz = vocab_chunk
        if chunk_sz is None and env_chunk.isdigit() and int(env_chunk) > 0:
            chunk_sz = int(env_chunk)
        if chunk_sz is None and (n_rows * vocab_size) >= 512_000_000:
            chunk_sz = 32768
        if chunk_sz is not None and chunk_sz > 0:
            return _chunked_linear_cross_entropy(
                input_or_logits,
                linear_weight,
                target,
                linear_bias=linear_bias,
                reduction=reduction,
                ignore_index=ignore_index,
                label_smoothing=label_smoothing,
                vocab_chunk=chunk_sz,
            )

    return _default_fused_ce(
        input_or_logits,
        target,
        linear_weight=linear_weight,
        linear_bias=linear_bias,
        weight=weight,
        reduction=reduction,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        vocab_chunk=vocab_chunk,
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


_GDN_NPU_OPS: tuple[Any, ...] | None = None
_GDN_EYE_CACHE: dict[tuple[str, int, Any], tp.Tensor] = {}
_GDN_TRIL_MASK_CACHE: dict[tuple[str, int], tp.Tensor] = {}
_GDN_SCHUR_MASKS_CACHE: dict[tuple[str, int], tuple[tp.Tensor, ...]] = {}
_GDN_PATCHED_MODULES: set[str] = set()


def _gdn_eye(c: int, device: Any, dtype: Any) -> tp.Tensor:
    key = (str(device), c, dtype)
    eye = _GDN_EYE_CACHE.get(key)
    if eye is None:
        eye = tp.eye(c, device=device, dtype=dtype).unsqueeze(0)
        _GDN_EYE_CACHE[key] = eye
    return eye


def _gdn_tril_mask(c: int, device: Any) -> tp.Tensor:
    key = (str(device), c)
    mask = _GDN_TRIL_MASK_CACHE.get(key)
    if mask is None:
        mask = tp.ones((c, c), dtype=tp.float32, device=device).tril()
        _GDN_TRIL_MASK_CACHE[key] = mask
    return mask


def _gdn_schur_masks(p2: int, device: Any) -> tuple[tp.Tensor, ...]:
    """Cached block-Schur masks for power-of-2 matrix size ``p2 <= 64``.

    Entry 0 masks the strictly lower-triangular diagonal blocks of width ``b0 = min(8, p2)``
    (exact Euler product has max binomial <= 20, zero overflow on correlated keys).
    Subsequent entries mask the off-diagonal Schur coupling blocks for widths 8->16->32->64.
    """
    key = (str(device), p2)
    cached = _GDN_SCHUR_MASKS_CACHE.get(key)
    if cached is not None:
        return cached
    idx = tp.arange(p2, device=device)
    r = idx.unsqueeze(1)
    c = idx.unsqueeze(0)
    b0 = min(8, p2)
    masks: list[tp.Tensor] = [(((r // b0) == (c // b0)) & (r > c)).float().unsqueeze(0)]
    b = b0
    while b < p2:
        nxt = b * 2
        m_off = (((r // nxt) == (c // nxt)) & ((r // b) > (c // b))).float().unsqueeze(0)
        masks.append(m_off)
        b = nxt
    out = tuple(masks)
    _GDN_SCHUR_MASKS_CACHE[key] = out
    return out


_TRITON_GDN_MOD: Any = None
_TRITON_GDN_CHECKED = False
_GDN_INIT_LOCK = threading.RLock()


def _triton_gdn_mod() -> Any:
    """Lazily load ``tensorplay_npu.compiler.triton_gdn`` when Triton-Ascend is usable."""
    global _TRITON_GDN_MOD, _TRITON_GDN_CHECKED
    if _TRITON_GDN_CHECKED:
        return _TRITON_GDN_MOD
    with _GDN_INIT_LOCK:
        if _TRITON_GDN_CHECKED:
            return _TRITON_GDN_MOD
        try:
            from .compiler import triton_gdn as _tg

            if _tg.triton_gdn_available():
                _TRITON_GDN_MOD = _tg
        except Exception:
            _TRITON_GDN_MOD = None
        _TRITON_GDN_CHECKED = True
        return _TRITON_GDN_MOD


def _get_npu_gdn_ops() -> tuple[Any, ...]:
    """Lazily register Ascend NPU GatedDeltaNet custom ops with exact autograd."""
    global _GDN_NPU_OPS
    if _GDN_NPU_OPS is not None:
        return _GDN_NPU_OPS
    with _GDN_INIT_LOCK:
        if _GDN_NPU_OPS is not None:
            return _GDN_NPU_OPS
        return _register_npu_gdn_ops_unlocked()


def _register_npu_gdn_ops_unlocked() -> tuple[Any, ...]:
    global _GDN_NPU_OPS

    library = tp.library

    @library.custom_op("npu_gdn::_chunk_decay_bwd", mutates_args=())
    def _npu_gdn_chunk_decay_bwd(
        grad_decay: tp.Tensor, decay: tp.Tensor, g: tp.Tensor
    ) -> tp.Tensor:
        c = int(g.shape[-1])
        if c in (16, 32, 64) and g.numel() > 0:
            tg = _triton_gdn_mod()
            if tg is not None:
                return tg.triton_gdn_chunk_decay_bwd(grad_decay, decay, g)
        # Exact closed-form derivative of exp(clamp_max(tril(g_i - g_j), 0)) * tril_mask:
        #   dg_i = sum_{j<=i} w_{ij} - sum_{k>=i} w_{ki}, where w = grad_decay * decay * tril_mask
        mask = _gdn_tril_mask(c, g.device)
        w = grad_decay * decay * mask
        # Clamp mask: entries where g_i - g_j > 0 have zero slope (g is non-positive cumsum,
        # so g_i - g_j <= 0 for j <= i in standard GDN, guard explicitly for general inputs).
        diff = g.unsqueeze(-1) - g.unsqueeze(-2)
        w = tp.where(diff <= 0.0, w, tp.zeros((), dtype=w.dtype, device=w.device))
        return w.sum(dim=-1) - w.sum(dim=-2)

    @_npu_gdn_chunk_decay_bwd.register_fake
    def _(grad_decay: tp.Tensor, decay: tp.Tensor, g: tp.Tensor) -> tp.Tensor:
        return tp.empty_like(g)

    @library.custom_op("npu_gdn::_chunk_decay_fwd", mutates_args=())
    def _npu_gdn_chunk_decay_fwd(g: tp.Tensor) -> tp.Tensor:
        c = int(g.shape[-1])
        if c in (16, 32, 64) and g.numel() > 0:
            tg = _triton_gdn_mod()
            if tg is not None:
                return tg.triton_gdn_chunk_decay_fwd(g)
        mask = _gdn_tril_mask(c, g.device)
        diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
        return diff.exp() * mask

    @_npu_gdn_chunk_decay_fwd.register_fake
    def _(g: tp.Tensor) -> tp.Tensor:
        return tp.empty((*g.shape, g.shape[-1]), dtype=g.dtype, device=g.device)

    def _decay_setup(ctx: Any, inputs: Any, output: Any) -> None:
        (g,) = inputs
        ctx.save_for_backward(output, g)

    def _decay_bwd(ctx: Any, grad_decay: Any) -> tuple[Any]:
        if grad_decay is None:
            return (None,)
        decay, g = ctx.saved_tensors
        return (_npu_gdn_chunk_decay_bwd(grad_decay, decay, g),)

    _npu_gdn_chunk_decay_fwd.register_autograd(_decay_bwd, setup_context=_decay_setup)

    @library.custom_op("npu_gdn::_unit_lower_tri_inv_bwd", mutates_args=())
    def _npu_gdn_inv_bwd(grad_inv: tp.Tensor, inv: tp.Tensor) -> tp.Tensor:
        orig_shape = inv.shape
        c = int(orig_shape[-1])
        m = inv.numel() // (c * c)
        a_3d = inv.reshape(m, c, c)
        da_3d = grad_inv.reshape(m, c, c)
        at_3d = a_3d.transpose(-1, -2)
        # Exact analytical inverse derivative: dL = tril((A^T @ dA) @ A^T, -1)
        dl = tp.bmm(tp.bmm(at_3d, da_3d), at_3d).tril(diagonal=-1)
        return dl.reshape(orig_shape)

    @_npu_gdn_inv_bwd.register_fake
    def _(grad_inv: tp.Tensor, inv: tp.Tensor) -> tp.Tensor:
        return tp.empty_like(inv)

    @library.custom_op("npu_gdn::_unit_lower_tri_inv_fwd", mutates_args=())
    def _npu_gdn_inv_fwd(strict_lower: tp.Tensor) -> tp.Tensor:
        orig_shape = strict_lower.shape
        c = int(orig_shape[-1])
        if c <= 1:
            return tp.ones(orig_shape, dtype=strict_lower.dtype, device=strict_lower.device)
        p2 = 1 << (c - 1).bit_length()
        l_in = strict_lower if strict_lower.dtype == tp.float32 else strict_lower.float()
        if p2 != c:
            pad = p2 - c
            l_in = F.pad(l_in, (0, pad, 0, pad))
        m = l_in.numel() // (p2 * p2)
        l_3d = l_in.reshape(m, p2, p2)
        # Masked Block Schur Complement:
        # 1) Exact Euler product on diagonal b0<=8 blocks (max binomial <= 20, zero
        #    overflow even on all-ones correlated slow-decay keys).
        # 2) Exact 2x2 Schur merges (8->16->32->64) via A += (A @ (L * M_b)) @ A
        #    with zero cat/stack/slice overhead and pure contiguous Cube BMMs.
        masks = _gdn_schur_masks(p2, l_3d.device)
        l0 = l_3d * masks[0]
        a = _gdn_eye(p2, l_3d.device, tp.float32) + l0
        p = l0
        step = 1
        b0 = min(8, p2)
        while step * 2 < b0:
            p = tp.bmm(p, p)
            a = tp.baddbmm(a, a, p)
            step *= 2
        for m_off in masks[1:]:
            a = tp.baddbmm(a, tp.bmm(a, l_3d * m_off), a)
        if p2 != c:
            a = a[:, :c, :c].contiguous()
        out = a.reshape(orig_shape)
        return out if out.dtype == strict_lower.dtype else out.to(strict_lower.dtype)

    @_npu_gdn_inv_fwd.register_fake
    def _(strict_lower: tp.Tensor) -> tp.Tensor:
        return tp.empty_like(strict_lower)

    def _inv_setup(ctx: Any, inputs: Any, output: Any) -> None:
        del inputs
        ctx.save_for_backward(output)

    def _inv_bwd(ctx: Any, grad_inv: Any) -> tuple[Any]:
        if grad_inv is None:
            return (None,)
        (inv,) = ctx.saved_tensors
        return (_npu_gdn_inv_bwd(grad_inv, inv),)

    _npu_gdn_inv_fwd.register_autograd(_inv_bwd, setup_context=_inv_setup)

    @library.custom_op("npu_gdn::_chunk_scan_bwd", mutates_args=())
    def _npu_gdn_scan_bwd(
        grad_out: tp.Tensor,
        grad_final_state: tp.Tensor | None,
        k_cumdecay: tp.Tensor,
        q_scaled: tp.Tensor,
        attn_all: tp.Tensor,
        last_exp: tp.Tensor,
        k_decay_t: tp.Tensor,
        states_hist: tp.Tensor,
        v_new_all: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
        from . import distributed as _dist

        lib = _dist._bindings()
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        qs_nkc = tp.cat((q_scaled, -k_cumdecay), dim=2).contiguous()
        att = attn_all if attn_all.is_contiguous() else attn_all.contiguous()
        le = last_exp if last_exp.is_contiguous() else last_exp.contiguous()
        kd = k_decay_t if k_decay_t.is_contiguous() else k_decay_t.contiguous()
        sh = states_hist if states_hist.is_contiguous() else states_hist.contiguous()
        vn = v_new_all if v_new_all.is_contiguous() else v_new_all.contiguous()

        nc, bh, c_len, dv = (int(d) for d in go.shape)
        dk = int(k_cumdecay.shape[3])
        dev = _npu_dev_index(go)
        mat_dt = go.dtype
        mat_code = _dist._dtype_code(go)
        low_prec = mat_dt != tp.float32

        if grad_final_state is not None:
            d_state = (
                grad_final_state.to(tp.float32).clone().contiguous()
                if grad_final_state.dtype != tp.float32
                else grad_final_state.clone().contiguous()
            )
        else:
            d_state = tp.zeros((bh, dk, dv), dtype=tp.float32, device=go.device)

        grad_attn = tp.empty((nc, bh, c_len, c_len), dtype=mat_dt, device=go.device)
        grad_v_new = tp.empty((nc, bh, c_len, dv), dtype=mat_dt, device=go.device)
        grad_qs_kc = tp.empty((nc, bh, 2 * c_len, dk), dtype=mat_dt, device=go.device)
        grad_le = tp.empty((nc, bh), dtype=tp.float32, device=go.device)
        grad_kd = tp.empty((nc, bh, dk, c_len), dtype=mat_dt, device=go.device)

        go_gvn = tp.empty((bh, 2 * c_len, dv), dtype=mat_dt, device=go.device)
        tmp_f32 = tp.empty((bh, dk, dv), dtype=tp.float32, device=go.device)
        st_lo = tp.empty((bh, dk, dv), dtype=mat_dt, device=go.device) if low_prec else None
        dst_lo = tp.empty((bh, dk, dv), dtype=mat_dt, device=go.device) if low_prec else None
        tmp_lo = tp.empty((bh, dk, dv), dtype=mat_dt, device=go.device) if low_prec else None

        rc = lib.tp_npu_gdn_chunk_scan_bwd(
            _dist._handle(go), _dist._handle(qs_nkc), _dist._handle(att),
            _dist._handle(le), _dist._handle(kd), _dist._handle(sh), _dist._handle(vn),
            _dist._handle(d_state),
            _dist._handle(grad_attn), _dist._handle(grad_v_new), _dist._handle(grad_qs_kc),
            _dist._handle(grad_le), _dist._handle(grad_kd),
            _dist._handle(st_lo) if st_lo is not None else ctypes.c_void_p(0),
            _dist._handle(dst_lo) if dst_lo is not None else ctypes.c_void_p(0),
            _dist._handle(go_gvn),
            _dist._handle(tmp_lo) if tmp_lo is not None else ctypes.c_void_p(0),
            _dist._handle(tmp_f32),
            nc, bh, c_len, dk, dv,
            mat_code, dev,
        )
        _dist._check_fused(rc)
        grad_qs = grad_qs_kc[:, :, :c_len, :]
        grad_kc = -grad_qs_kc[:, :, c_len:, :]
        return (grad_v_new, grad_kc, grad_qs, grad_attn, grad_le, grad_kd, d_state)

    @_npu_gdn_scan_bwd.register_fake
    def _(
        grad_out: tp.Tensor,
        grad_final_state: tp.Tensor | None,
        k_cumdecay: tp.Tensor,
        q_scaled: tp.Tensor,
        attn_all: tp.Tensor,
        last_exp: tp.Tensor,
        k_decay_t: tp.Tensor,
        states_hist: tp.Tensor,
        v_new_all: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
        del grad_final_state, states_hist, v_new_all
        _nc, bh, _c, dv = grad_out.shape
        dk = k_cumdecay.shape[-1]
        return (
            tp.empty_like(grad_out),
            tp.empty_like(k_cumdecay),
            tp.empty_like(q_scaled),
            tp.empty_like(attn_all),
            tp.empty_like(last_exp),
            tp.empty_like(k_decay_t),
            tp.empty((bh, dk, dv), dtype=tp.float32, device=grad_out.device),
        )

    @library.custom_op("npu_gdn::_chunk_scan_fwd", mutates_args=())
    def _npu_gdn_scan_fwd(
        value: tp.Tensor,
        k_cumdecay: tp.Tensor,
        q_scaled: tp.Tensor,
        attn_all: tp.Tensor,
        last_exp: tp.Tensor,
        k_decay_t: tp.Tensor,
        initial_state: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
        from . import distributed as _dist

        lib = _dist._bindings()
        val = value if value.is_contiguous() else value.contiguous()
        kc_qs = tp.cat((k_cumdecay, q_scaled), dim=2).contiguous()
        att = attn_all if attn_all.is_contiguous() else attn_all.contiguous()
        le = last_exp if last_exp.is_contiguous() else last_exp.contiguous()
        kd = k_decay_t if k_decay_t.is_contiguous() else k_decay_t.contiguous()
        st0 = initial_state if initial_state.is_contiguous() else initial_state.contiguous()

        nc, bh, c_len, dv = (int(d) for d in val.shape)
        dk = int(k_cumdecay.shape[3])
        dev = _npu_dev_index(val)
        mat_dt = val.dtype
        mat_code = _dist._dtype_code(val)
        low_prec = mat_dt != tp.float32

        states_hist = tp.empty((nc + 1, bh, dk, dv), dtype=tp.float32, device=val.device)
        states_hist[0].copy_(st0)
        v_new_all = tp.empty((nc, bh, c_len, dv), dtype=mat_dt, device=val.device)
        out = tp.empty((nc, bh, c_len, dv), dtype=mat_dt, device=val.device)
        both = tp.empty((bh, 2 * c_len, dv), dtype=mat_dt, device=val.device)
        st_lo = tp.empty((bh, dk, dv), dtype=mat_dt, device=val.device) if low_prec else None
        tmp_lo = tp.empty((bh, dk, dv), dtype=mat_dt, device=val.device) if low_prec else None
        tmp_f32 = tp.empty((bh, dk, dv), dtype=tp.float32, device=val.device) if low_prec else None

        rc = lib.tp_npu_gdn_chunk_scan_fwd(
            _dist._handle(val), _dist._handle(kc_qs), _dist._handle(att),
            _dist._handle(le), _dist._handle(kd),
            _dist._handle(states_hist), _dist._handle(v_new_all), _dist._handle(out),
            _dist._handle(st_lo) if st_lo is not None else ctypes.c_void_p(0),
            _dist._handle(both),
            _dist._handle(tmp_lo) if tmp_lo is not None else ctypes.c_void_p(0),
            _dist._handle(tmp_f32) if tmp_f32 is not None else ctypes.c_void_p(0),
            nc, bh, c_len, dk, dv,
            mat_code, dev,
        )
        _dist._check_fused(rc)
        return (out, states_hist[nc], states_hist, v_new_all)

    @_npu_gdn_scan_fwd.register_fake
    def _(
        value: tp.Tensor,
        k_cumdecay: tp.Tensor,
        q_scaled: tp.Tensor,
        attn_all: tp.Tensor,
        last_exp: tp.Tensor,
        k_decay_t: tp.Tensor,
        initial_state: tp.Tensor,
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
        del q_scaled, attn_all, last_exp, k_decay_t, initial_state
        nc, bh, c_len, dv = value.shape
        dk = k_cumdecay.shape[-1]
        return (
            tp.empty((nc, bh, c_len, dv), dtype=value.dtype, device=value.device),
            tp.empty((bh, dk, dv), dtype=tp.float32, device=value.device),
            tp.empty((nc + 1, bh, dk, dv), dtype=tp.float32, device=value.device),
            tp.empty((nc, bh, c_len, dv), dtype=value.dtype, device=value.device),
        )

    def _scan_setup(ctx: Any, inputs: Any, output: Any) -> None:
        _, k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, _ = inputs
        _, _, states_hist, v_new_all = output
        ctx.save_for_backward(
            k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, states_hist, v_new_all
        )

    def _scan_bwd(
        ctx: Any, grad_out: Any, grad_final_state: Any, _grad_sh: Any, _grad_vn: Any
    ) -> tuple[Any, ...]:
        k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, states_hist, v_new_all = (
            ctx.saved_tensors
        )
        if grad_out is None:
            grad_out = tp.zeros_like(v_new_all)
        return _npu_gdn_scan_bwd(
            grad_out,
            grad_final_state,
            k_cumdecay,
            q_scaled,
            attn_all,
            last_exp,
            k_decay_t,
            states_hist,
            v_new_all,
        )

    _npu_gdn_scan_fwd.register_autograd(_scan_bwd, setup_context=_scan_setup)

    _GDN_NPU_OPS = (_npu_gdn_chunk_decay_fwd, _npu_gdn_inv_fwd, _npu_gdn_scan_fwd)
    return _GDN_NPU_OPS


def chunk_gated_delta_rule_npu(
    q: tp.Tensor,
    k: tp.Tensor,
    v: tp.Tensor,
    g: tp.Tensor,
    beta: tp.Tensor,
    *,
    scale: float | None = None,
    chunk_size: int = 64,
    initial_state: tp.Tensor | None = None,
    return_final_state: bool = False,
) -> tp.Tensor | tuple[tp.Tensor, tp.Tensor]:
    """Ascend NPU BF16-Cube chunked gated delta rule with exact FP32 state and autograd.

    Accepts heads-first ``[B, H, L, D]`` inputs, accelerates the unit lower-triangular
    inverse via exact Euler-product ``bmm``/``baddbmm`` + analytical backward, and runs
    the inter-chunk recurrence in native C++ chunk-major layout with zero Python loops.
    """
    orig_dtype = q.dtype
    batch, heads, tokens, key_dim = (int(d) for d in k.shape)
    value_dim = int(v.shape[-1])
    scale = key_dim**-0.5 if scale is None else float(scale)
    if tokens == 0:
        empty = tp.empty((batch, heads, 0, value_dim), dtype=orig_dtype, device=q.device)
        if return_final_state:
            st0 = (
                initial_state.to(dtype=tp.float32, device=q.device)
                if initial_state is not None
                else tp.zeros((batch, heads, key_dim, value_dim), dtype=tp.float32, device=q.device)
            )
            return empty, st0
        return empty

    if tokens < chunk_size:
        chunk_size = min(chunk_size, 1 << (tokens - 1).bit_length())
    pad = (-tokens) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    total = tokens + pad
    chunks = total // chunk_size
    bh = batch * heads

    decay_op, inv_op, scan_op = _get_npu_gdn_ops()
    mat_dtype = orig_dtype if orig_dtype in (tp.bfloat16, tp.float16) else tp.float32

    q_m = (q if q.dtype == mat_dtype else q.to(mat_dtype)) * scale
    k_m = k if k.dtype == mat_dtype else k.to(mat_dtype)
    v_m = v if v.dtype == mat_dtype else v.to(mat_dtype)
    beta_m = (beta if beta.dtype == mat_dtype else beta.to(mat_dtype)).unsqueeze(-1)
    v_beta = v_m * beta_m
    k_beta = k_m * beta_m

    # Chunk-major [NC, BH, C, D] layout so every chunk slice is contiguous in C++ scan.
    def _to_chunk_major(x: tp.Tensor, d: int) -> tp.Tensor:
        return x.reshape(bh, chunks, chunk_size, d).transpose(0, 1).contiguous()

    q_cm = _to_chunk_major(q_m, key_dim)
    k_cm = _to_chunk_major(k_m, key_dim)
    kb_cm = _to_chunk_major(k_beta, key_dim)
    vb_cm = _to_chunk_major(v_beta, value_dim)
    g_cm = g.float().reshape(bh, chunks, chunk_size).transpose(0, 1).contiguous().cumsum(dim=-1)

    decay = decay_op(g_cm)  # [NC, BH, C, C] float32
    kk_f32 = tp.matmul(kb_cm, k_cm.transpose(-1, -2)).float()
    inner = -(kk_f32 * decay).tril(diagonal=-1)
    inverse = inv_op(inner)  # [NC, BH, C, C] float32

    g_exp = g_cm.clamp(max=0.0).exp()  # [NC, BH, C] float32
    last_exp = g_exp[..., -1].contiguous()  # [NC, BH] float32
    inv_m = inverse if mat_dtype == tp.float32 else inverse.to(mat_dtype)
    g_exp_m = (g_exp if mat_dtype == tp.float32 else g_exp.to(mat_dtype)).unsqueeze(-1)
    k_dec_m = (g_cm[..., -1:] - g_cm).clamp(max=0.0).exp()
    if mat_dtype != tp.float32:
        k_dec_m = k_dec_m.to(mat_dtype)

    value = tp.matmul(inv_m, vb_cm)  # [NC, BH, C, Dv]
    k_cumdecay = tp.matmul(inv_m, kb_cm * g_exp_m)  # [NC, BH, C, Dk]
    attn_f32 = tp.matmul(q_cm, k_cm.transpose(-1, -2)).float() * decay
    attn_all = attn_f32 if mat_dtype == tp.float32 else attn_f32.to(mat_dtype)
    q_scaled = q_cm * g_exp_m  # [NC, BH, C, Dk]
    k_decay_t = (k_cm * k_dec_m.unsqueeze(-1)).transpose(-1, -2).contiguous()  # [NC, BH, Dk, C]

    state = (
        initial_state.to(dtype=tp.float32, device=q.device).reshape(bh, key_dim, value_dim)
        if initial_state is not None
        else tp.zeros((bh, key_dim, value_dim), dtype=tp.float32, device=q.device)
    )

    out_cm, final_state_3d, _, _ = scan_op(
        value, k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, state
    )
    out = (
        out_cm.transpose(0, 1)
        .contiguous()
        .reshape(batch, heads, total, value_dim)[:, :, :tokens]
    )
    if return_final_state:
        return out, final_state_3d.reshape(batch, heads, key_dim, value_dim)
    return out


def _patch_gdn_module(mod_name: str, mod: Any) -> None:
    if mod_name in _GDN_PATCHED_MODULES:
        return
    if mod_name == "tensorplay.nn.modules.gated_delta":
        orig_fast = getattr(mod, "chunk_gated_delta_rule_fast", None)
        if callable(orig_fast) and not getattr(orig_fast, "_tp_npu_wrapped", False):

            def _wrapped_fast(
                q: tp.Tensor,
                k: tp.Tensor,
                v: tp.Tensor,
                g: tp.Tensor,
                beta: tp.Tensor,
                *,
                scale: float | None = None,
                chunk_size: int = 64,
                initial_state: tp.Tensor | None = None,
                return_final_state: bool = False,
            ):
                if _is_npu_tensor(q) and chunk_size <= 64:
                    return chunk_gated_delta_rule_npu(
                        q,
                        k,
                        v,
                        g,
                        beta,
                        scale=scale,
                        chunk_size=chunk_size,
                        initial_state=initial_state,
                        return_final_state=return_final_state,
                    )
                return orig_fast(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    scale=scale,
                    chunk_size=chunk_size,
                    initial_state=initial_state,
                    return_final_state=return_final_state,
                )

            _wrapped_fast._tp_npu_wrapped = True  # type: ignore[attr-defined]
            mod.chunk_gated_delta_rule_fast = _wrapped_fast
        _GDN_PATCHED_MODULES.add(mod_name)
    elif mod_name in ("megatrain.models.qwen4", "megatrain.models.generic_causal_lm"):
        orig_fn = getattr(mod, "chunk_gated_delta_rule", None)
        if callable(orig_fn) and not getattr(orig_fn, "_tp_npu_wrapped", False):

            def _wrapped_qwen4_gdn(
                q: tp.Tensor,
                k: tp.Tensor,
                v: tp.Tensor,
                g: tp.Tensor,
                beta: tp.Tensor,
                *,
                scale: float | None = None,
                chunk_size: int = 64,
                initial_state: tp.Tensor | None = None,
                return_final_state: bool = False,
            ):
                if _is_npu_tensor(q) and chunk_size <= 64:
                    return chunk_gated_delta_rule_npu(
                        q,
                        k,
                        v,
                        g,
                        beta,
                        scale=scale,
                        chunk_size=chunk_size,
                        initial_state=initial_state,
                        return_final_state=return_final_state,
                    )
                return orig_fn(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    scale=scale,
                    chunk_size=chunk_size,
                    initial_state=initial_state,
                    return_final_state=return_final_state,
                )

            _wrapped_qwen4_gdn._tp_npu_wrapped = True  # type: ignore[attr-defined]
            mod.chunk_gated_delta_rule = _wrapped_qwen4_gdn

        if mod_name == "megatrain.models.generic_causal_lm":
            gdn_cls = getattr(mod, "GenericTrainingGatedDeltaNet", None)
            fused_multi = getattr(mod, "_fused_multi_linear", None)
            if gdn_cls is not None:
                orig_step = getattr(gdn_cls, "_recurrent_step", None)
                if callable(orig_step) and not getattr(orig_step, "_tp_npu_wrapped", False):

                    def _wrapped_recurrent_step(
                        self: Any,
                        qt: tp.Tensor,
                        kt: tp.Tensor,
                        vt: tp.Tensor,
                        log_decay_t: tp.Tensor,
                        beta_t: tp.Tensor,
                        state: tp.Tensor,
                    ) -> tuple[tp.Tensor, tp.Tensor]:
                        if _is_npu_tensor(qt) and not tp.is_grad_enabled():
                            tg = _triton_gdn_mod()
                            if tg is not None:
                                capturing = bool(tp.npu.is_current_stream_capturing())
                                return tg.triton_gdn_recurrent_step(
                                    qt,
                                    kt,
                                    vt,
                                    log_decay_t,
                                    beta_t,
                                    state,
                                    self.scale,
                                    inplace=capturing,
                                )
                        return orig_step(self, qt, kt, vt, log_decay_t, beta_t, state)

                    _wrapped_recurrent_step._tp_npu_wrapped = True  # type: ignore[attr-defined]
                    gdn_cls._recurrent_step = _wrapped_recurrent_step

                orig_fwd = getattr(gdn_cls, "forward", None)
                if callable(orig_fwd) and not getattr(orig_fwd, "_tp_npu_wrapped", False):

                    def _wrapped_gdn_forward(
                        self: Any,
                        hidden: tp.Tensor,
                        rotary: Any,
                        position_ids: tp.Tensor,
                        attention_mask: tp.Tensor | None,
                        *,
                        use_chunked: bool = True,
                        past_key_value: tuple[tp.Tensor, tp.Tensor] | None = None,
                        use_cache: bool = False,
                    ):
                        batch, seq_len, _ = hidden.shape
                        tg = _triton_gdn_mod() if _is_npu_tensor(hidden) else None
                        if (
                            tg is None
                            or seq_len <= 1
                            or not use_chunked
                            or self.chunk_size > 64
                            or self.key_head_dim != self.value_head_dim
                        ):
                            return orig_fwd(
                                self,
                                hidden,
                                rotary,
                                position_ids,
                                attention_mask,
                                use_chunked=use_chunked,
                                past_key_value=past_key_value,
                                use_cache=use_cache,
                            )

                        del rotary, position_ids
                        fused_qkv_z = (
                            fused_multi(hidden, (self.in_proj_qkv, self.in_proj_z))
                            if callable(fused_multi)
                            else None
                        )
                        if fused_qkv_z is not None:
                            mixed_qkv, z = fused_qkv_z
                        else:
                            mixed_qkv = self.in_proj_qkv(hidden)
                            z = self.in_proj_z(hidden)
                        fused_ba = (
                            fused_multi(hidden, (self.in_proj_b, self.in_proj_a))
                            if callable(fused_multi)
                            else None
                        )
                        if fused_ba is not None:
                            b, a = fused_ba
                        else:
                            b = self.in_proj_b(hidden)
                            a = self.in_proj_a(hidden)

                        prior_conv: tp.Tensor | None = None
                        prior_state: tp.Tensor | None = None
                        if past_key_value is not None:
                            raw_conv, prior_state = past_key_value
                            if raw_conv is not None:
                                prior_conv = (
                                    raw_conv.squeeze(1) if raw_conv.ndim == 4 else raw_conv
                                )

                        active_bool: tp.Tensor | None = None
                        active_f32: tp.Tensor | None = None
                        if attention_mask is not None and not getattr(
                            self, "_unpadded_fast_path", False
                        ):
                            cur_mask = (
                                attention_mask[:, -seq_len:]
                                if int(attention_mask.shape[1]) >= seq_len
                                else attention_mask
                            )
                            active_bool = cur_mask.to(tp.bool)
                            active_f32 = active_bool.to(tp.float32)
                            mixed_qkv = mixed_qkv * active_bool.to(mixed_qkv.dtype).unsqueeze(-1)

                        k_m1 = self.conv_kernel_dim - 1
                        next_conv: tp.Tensor | None = None
                        inp = mixed_qkv.transpose(1, 2)
                        if k_m1 > 0:
                            prefix = (
                                prior_conv
                                if prior_conv is not None
                                else tp.zeros(
                                    (batch, self.conv_width, k_m1),
                                    dtype=inp.dtype,
                                    device=inp.device,
                                )
                            )
                            combined = tp.cat((prefix, inp), dim=-1)
                            conv_out = F.silu(self.conv1d(combined).transpose(1, 2))
                            if use_cache:
                                next_conv = combined[:, :, -k_m1:]
                        else:
                            conv_out = F.silu(self.conv1d(inp).transpose(1, 2))
                            if use_cache:
                                next_conv = tp.empty(
                                    (batch, self.conv_width, 0),
                                    dtype=inp.dtype,
                                    device=inp.device,
                                )

                        mat_dt = (
                            hidden.dtype
                            if hidden.dtype in (tp.bfloat16, tp.float16)
                            else tp.float32
                        )
                        q_in, k_in, v_in = tg.triton_gdn_qkv_prep(
                            conv_out,
                            self.num_key_heads,
                            self.num_value_heads,
                            self.key_head_dim,
                            out_dtype=mat_dt,
                            eps=1e-6,
                        )
                        log_decay = -tp.exp(self.A_log.float()).reshape(1, 1, -1) * F.softplus(
                            a.float() + self.dt_bias.float().reshape(1, 1, -1)
                        )
                        beta = tp.sigmoid(b.float())
                        if active_f32 is not None:
                            m4 = active_bool.to(mat_dt).unsqueeze(1).unsqueeze(-1)  # type: ignore[union-attr]
                            k_in = k_in * m4
                            v_in = v_in * m4
                            m3 = active_f32.unsqueeze(-1)
                            log_decay = log_decay * m3
                            beta = beta * m3

                        res = chunk_gated_delta_rule_npu(
                            q_in,
                            k_in,
                            v_in,
                            log_decay.transpose(1, 2),
                            beta.transpose(1, 2),
                            scale=self.scale,
                            chunk_size=self.chunk_size,
                            initial_state=prior_state,
                            return_final_state=use_cache,
                        )
                        next_state: tp.Tensor | None = None
                        if use_cache:
                            core_h, next_state = res
                            core = core_h.transpose(1, 2)
                        else:
                            core = res.transpose(1, 2)

                        gated = tg.triton_gdn_gated_rms_norm(
                            core,
                            z,
                            self.norm.weight,
                            eps=self.eps,
                            gate_type=self.output_gate_type,
                            out_dtype=hidden.dtype,
                        )
                        out = self.out_proj(gated.reshape(batch, seq_len, self.value_width))
                        if use_cache:
                            assert next_conv is not None and next_state is not None
                            return out, (next_conv.unsqueeze(1), next_state)
                        return out

                    _wrapped_gdn_forward._tp_npu_wrapped = True  # type: ignore[attr-defined]
                    gdn_cls.forward = _wrapped_gdn_forward

            dec_cls = getattr(mod, "GenericTrainingDecoderLayer", None)
            if dec_cls is not None:
                orig_dec_fwd = getattr(dec_cls, "forward", None)
                if callable(orig_dec_fwd) and not getattr(orig_dec_fwd, "_tp_npu_wrapped", False):
                    _decode_pools: dict[int, Any] = {}

                    def _get_decode_pool(dev_idx: int) -> Any:
                        with _GDN_INIT_LOCK:
                            pool = _decode_pools.get(dev_idx)
                            if pool is None:
                                with tp.npu.device(dev_idx):
                                    pool = tp.npu.MemPool()
                                _decode_pools[dev_idx] = pool
                            return pool

                    def _wrapped_decoder_forward(
                        self: Any,
                        hidden: tp.Tensor,
                        rotary: Any,
                        position_ids: tp.Tensor,
                        attention_mask: tp.Tensor | None,
                        *,
                        past_key_value: tuple[tp.Tensor, tp.Tensor] | None = None,
                        use_cache: bool = False,
                        routed_experts: tp.Tensor | None = None,
                        record_routing: bool = False,
                    ):
                        if (
                            getattr(self, "is_gdn", False)
                            and not getattr(self, "is_moe", False)
                            and not self.training
                            and not tp.is_grad_enabled()
                            and use_cache
                            and past_key_value is not None
                            and routed_experts is None
                            and not record_routing
                            and int(hidden.shape[1]) == 1
                            and _is_npu_tensor(hidden)
                            and past_key_value[0] is not None
                            and past_key_value[1] is not None
                            and _is_npu_tensor(past_key_value[0])
                            and _is_npu_tensor(past_key_value[1])
                            and not tp.npu.is_current_stream_capturing()
                            and os.environ.get("TP_NPU_GDN_DECODE_GRAPH", "1") != "0"
                        ):
                            dev_idx = _npu_dev_index(hidden)
                            block = getattr(self, "_tp_npu_gdn_decode_block", None)
                            if block is None or getattr(block, "_device_index", -1) != dev_idx:
                                from .compiler.runtime import ACLGraphStaticBlock

                                def _step_fn(
                                    in_t: tuple[tp.Tensor, ...],
                                    st_t: tuple[tp.Tensor, ...],
                                ) -> tuple[tuple[tp.Tensor, ...], tuple[tp.Tensor, ...]]:
                                    m_in = in_t[1] if len(in_t) > 1 else None
                                    out_t, nxt_pkv = orig_dec_fwd(
                                        self,
                                        in_t[0],
                                        None,
                                        None,
                                        m_in,
                                        past_key_value=(st_t[0], st_t[1]),
                                        use_cache=True,
                                    )
                                    return (out_t,), (nxt_pkv[0], nxt_pkv[1])

                                block = ACLGraphStaticBlock(
                                    _step_fn,
                                    device_index=dev_idx,
                                    pool=_get_decode_pool(dev_idx),
                                    max_entries=1,
                                )
                                self._tp_npu_gdn_decode_block = block

                            if attention_mask is not None:
                                # Clone when sliced so B=1 does not retain a growing stride[0].
                                mask_step = (
                                    attention_mask[:, -1:].clone()
                                    if int(attention_mask.shape[1]) > 1
                                    else attention_mask.contiguous()
                                )
                                in_tup: tuple[tp.Tensor, ...] = (hidden, mask_step)
                            else:
                                in_tup = (hidden,)
                            outs, next_states = block(
                                in_tup, (past_key_value[0], past_key_value[1])
                            )
                            return outs[0], (next_states[0], next_states[1])

                        if self.training:
                            old_blk = getattr(self, "_tp_npu_gdn_decode_block", None)
                            if old_blk is not None:
                                old_blk.clear()
                                self._tp_npu_gdn_decode_block = None

                        return orig_dec_fwd(
                            self,
                            hidden,
                            rotary,
                            position_ids,
                            attention_mask,
                            past_key_value=past_key_value,
                            use_cache=use_cache,
                            routed_experts=routed_experts,
                            record_routing=record_routing,
                        )

                    _wrapped_decoder_forward._tp_npu_wrapped = True  # type: ignore[attr-defined]
                    dec_cls.forward = _wrapped_decoder_forward
        _GDN_PATCHED_MODULES.add(mod_name)


_GDN_TARGET_MODULES = frozenset(
    {
        "tensorplay.nn.modules.gated_delta",
        "megatrain.models.qwen4",
        "megatrain.models.generic_causal_lm",
    }
)


class _GdnLazyPatchLoader:
    def __init__(self, orig_loader: Any, fullname: str) -> None:
        self._orig = orig_loader
        self._fullname = fullname

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._orig.exec_module(module)
        _patch_gdn_module(self._fullname, module)


class _GdnLazyPatchFinder:
    def __init__(self) -> None:
        self._in_find = False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if self._in_find or fullname not in _GDN_TARGET_MODULES:
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _GdnLazyPatchLoader(spec.loader, fullname)
                    return spec
            return None
        finally:
            self._in_find = False


_GDN_FINDER: _GdnLazyPatchFinder | None = None


def _install_gdn_lazy_hook() -> None:
    global _GDN_FINDER
    for name in _GDN_TARGET_MODULES:
        mod = sys.modules.get(name)
        if mod is not None:
            _patch_gdn_module(name, mod)
    if _GDN_FINDER is None:
        _GDN_FINDER = _GdnLazyPatchFinder()
        sys.meta_path.insert(0, _GDN_FINDER)


_OP_TABLE: dict[str, Any] = {
    "paged_attention": _npu_paged_attention,
    "varlen_flash_attn": _npu_varlen_flash_attn,
    "rms_norm": _npu_rms_norm,
    "fused_add_rms_norm": _npu_fused_add_rms_norm,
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
    "grouped_sparse_attention": _npu_grouped_sparse_attention,
    "mhc_residual": _npu_mhc_residual,
    "rope_and_cache_write": _npu_rope_and_cache_write,
    "pack_linear_weight": _npu_pack_linear_weight,
    "packed_linear": _npu_packed_linear,
    "offset_rms_norm": _npu_offset_rms_norm,
    "clipped_swiglu": _npu_clipped_swiglu,
    "moe_gating_topk_softmax": _npu_moe_gating_topk_softmax,
    "moe_init_routing": _npu_moe_init_routing,
    "moe_finalize_routing": _npu_moe_finalize_routing,
    "matmul_all_reduce": _npu_matmul_all_reduce,
    "fused_qkv_norm_rope_cache_write": _npu_fused_qkv_norm_rope_cache_write,
    "kv_rms_norm_rope_cache": _npu_kv_rms_norm_rope_cache,
    "fused_add_rms_norm_dynamic_quant": _npu_fused_add_rms_norm_dynamic_quant,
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

    if hasattr(F, "_FUSED_RMS_NORM_DEVICES"):
        F._FUSED_RMS_NORM_DEVICES = F._FUSED_RMS_NORM_DEVICES | {"npu"}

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
    _install_gdn_lazy_hook()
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
