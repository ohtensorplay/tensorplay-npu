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
    if not interleaved:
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
        silu_and_mul = getattr(tp_ops, "silu_and_mul", None) if tp_ops is not None else None
        if callable(silu_and_mul):
            try:
                return silu_and_mul(x_or_gate)
            except Exception:
                pass
        gate, up_part = x_or_gate.chunk(2, dim=-1)
        return F.silu(gate) * up_part
    silu_mul = getattr(tp_ops, "silu_mul", None) if tp_ops is not None else None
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
    """Gather paged KV slots and dispatch through CANN 9.2 Flash/FIAV5 SDPA."""
    squeeze_q = query.dim() == 3
    q4 = query.unsqueeze(2) if squeeze_q else query
    batch, num_heads, q_len, head_dim = q4.shape
    block_size = int(key_cache.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    v_dim = int(value_cache.shape[3])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    if softcap != 0.0 or window_size != (-1, -1) or head_dim != v_dim:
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

    flat_k = key_cache.reshape(-1, num_kv_heads, head_dim)
    flat_v = value_cache.reshape(-1, num_kv_heads, v_dim)
    seq_lens = [int(seqused_k[b].item()) for b in range(batch)]
    repeat_factor = num_heads // num_kv_heads if num_heads % num_kv_heads == 0 else 1
    outputs: list[tp.Tensor] = []

    for b in range(batch):
        kv_len = seq_lens[b]
        if kv_len <= 0:
            outputs.append(
                tp.zeros((1, num_heads, q_len, v_dim), dtype=q4.dtype, device=q4.device)
            )
            continue
        n_blocks = (kv_len + block_size - 1) // block_size
        blocks = block_table[b, :n_blocks].long()
        offsets = tp.arange(block_size, device=q4.device, dtype=tp.int64)
        slots = (blocks.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)[:kv_len]
        kb = flat_k[slots].transpose(0, 1).unsqueeze(0)
        vb = flat_v[slots].transpose(0, 1).unsqueeze(0)
        if repeat_factor > 1:
            kb = kb.repeat_interleave(repeat_factor, dim=1)
            vb = vb.repeat_interleave(repeat_factor, dim=1)
        qb = q4[b : b + 1]
        use_causal = bool(causal and q_len > 1 and q_len == kv_len)
        ob = F.scaled_dot_product_attention(
            qb, kb, vb, scale=attn_scale, is_causal=use_causal
        )
        outputs.append(ob.to(q4.dtype))

    result = tp.cat(outputs, dim=0)
    return result.squeeze(2) if squeeze_q else result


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
    """Dispatch packed variable-length attention through CANN 9.2 FlashAttention."""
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
    npu_ops = getattr(tp.ops, "npu", None)
    quant_mm = getattr(npu_ops, "quant_matmul", None) if npu_ops is not None else None
    if callable(quant_mm) and x.dtype == tp.int8 and weight.dtype == tp.int8:
        try:
            scale = (scale_a.to(tp.float32) * scale_b.to(tp.float32)).reshape(-1)
            out = quant_mm(x, weight, scale)
            if bias is not None:
                out = out + bias
            return out.to(out_dtype) if out_dtype is not None else out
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
            fused_fn(
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_list,
                state_steps,
                float(lr),
                float(beta1),
                float(beta2),
                float(weight_decay),
                float(eps),
                bool(amsgrad),
                bool(maximize),
                grad_scale,
                found_inf,
            )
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
    from tensorplay.ops.mega import _default_deform_conv2d

    return _default_deform_conv2d(
        input,
        offset,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        mask=mask,
    )


def _npu_pinned_host_alloc(
    shape_or_numel: int | tuple[int, ...] | list[int],
    dtype: Any = None,
    *,
    require_pinned: bool = False,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_pinned_host_alloc

    return _default_pinned_host_alloc(
        shape_or_numel,
        dtype=dtype,
        require_pinned=require_pinned,
    )


def _npu_dequantize_nf4(
    state: dict[str, Any],
    *,
    dtype: Any | None = None,
    codebook: tp.Tensor | None = None,
) -> tp.Tensor:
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
