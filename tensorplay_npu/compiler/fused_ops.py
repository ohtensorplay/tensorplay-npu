"""High-bandwidth Triton-Ascend & CANN fused ops used by ``backend="npu"`` graph passes."""

from __future__ import annotations

import tensorplay as tp

__all__ = ["fused_swiglu_2in"]

_SWIGLU_TRITON_KERNELS: dict[int, object] = {}


def _get_swiglu_kernel():
    if _SWIGLU_TRITON_KERNELS:
        return _SWIGLU_TRITON_KERNELS[0]

    from .. import _stax_npu

    _stax_npu.register_stax_npu_backend(eager=True)
    import triton
    import triton.language as tl

    # Triton resolves ``tl`` from the defining function's module globals.
    globals()["tl"] = tl

    @triton.jit
    def _swiglu_2in_bf16_kernel(
        g_ptr, u_ptr, out_ptr, n_elements, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        uv = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (gv * tl.sigmoid(gv)) * uv
        tl.store(out_ptr + offs, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _swiglu_2in_fp16_kernel(
        g_ptr, u_ptr, out_ptr, n_elements, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        gv = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        uv = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (gv * tl.sigmoid(gv)) * uv
        tl.store(out_ptr + offs, out.to(tl.float16), mask=mask)

    @triton.jit
    def _swiglu_2in_fp32_kernel(
        g_ptr, u_ptr, out_ptr, n_elements, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        gv = tl.load(g_ptr + offs, mask=mask, other=0.0)
        uv = tl.load(u_ptr + offs, mask=mask, other=0.0)
        out = (gv * tl.sigmoid(gv)) * uv
        tl.store(out_ptr + offs, out, mask=mask)

    _SWIGLU_TRITON_KERNELS[0] = (
        _swiglu_2in_bf16_kernel,
        _swiglu_2in_fp16_kernel,
        _swiglu_2in_fp32_kernel,
    )
    return _SWIGLU_TRITON_KERNELS[0]


def fused_swiglu_2in(gate: tp.Tensor, up: tp.Tensor) -> tp.Tensor:
    """Single-pass fused ``silu(gate) * up`` on Ascend NPU (8192-elem UB tiling)."""

    if (
        gate.device.type == "npu"
        and up.device.type == "npu"
        and gate.dtype == up.dtype
        and gate.shape == up.shape
        and gate.numel() >= 4096
        and gate.dtype in (tp.bfloat16, tp.float16, tp.float32)
    ):
        try:
            g = gate if gate.is_contiguous() else gate.contiguous()
            u = up if up.is_contiguous() else up.contiguous()
            out = tp.empty_like(g)
            n = int(g.numel())
            block = 8192 if n >= 65536 else 4096
            grid = ((n + block - 1) // block,)
            k_bf16, k_fp16, k_fp32 = _get_swiglu_kernel()
            if g.dtype == tp.bfloat16:
                k_bf16[grid](g, u, out, n, BLOCK=block)
            elif g.dtype == tp.float16:
                k_fp16[grid](g, u, out, n, BLOCK=block)
            else:
                k_fp32[grid](g, u, out, n, BLOCK=block)
            return out
        except Exception:
            pass
    return tp.nn.functional.silu(gate) * up
