# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Triton-Ascend 3.6 fused GatedDeltaNet (GDN) kernels for Ascend A3.

Targets the Ascend 910B/A3 192 KiB Unified Buffer (UB) and 48-core AIV array
with single-pass fused kernels that eliminate intermediate HBM round-trips and
cut saved activation VRAM:

* :func:`triton_gdn_chunk_decay` / :func:`triton_gdn_chunk_decay_fwd` /
  :func:`triton_gdn_chunk_decay_bwd`: 16 KiB UB ``64x64`` lower-triangular
  decay matrix forward and 32 KiB UB analytical backward.
* :func:`triton_gdn_qkv_prep`: fused ``split(q, k, v)`` + FP32 L2-norm on
  key heads + head-repeat + ``[B, H, L, D]`` transpose (forward + analytical
  backward), avoiding FP32 ``v`` round-trips.
* :func:`triton_gdn_gated_rms_norm`: fused FP32 RMSNorm + SiLU/Sigmoid output
  gate writing directly to low-precision output (forward + grid-strided
  backward with optional frozen-weight fast path).
* :func:`triton_gdn_recurrent_step`: single-pass 16 KiB UB O(1) decode state
  update (3x less state HBM traffic, natively capturable in ACLGraph).

``triton`` is imported lazily on first Ascend NPU kernel invocation so
importing ``tensorplay`` or ``tensorplay_npu`` never leaks ``triton``.
"""

from __future__ import annotations

import threading
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

__all__ = [
    "triton_gdn_available",
    "triton_gdn_chunk_decay",
    "triton_gdn_chunk_decay_bwd",
    "triton_gdn_chunk_decay_fwd",
    "triton_gdn_gated_rms_norm",
    "triton_gdn_qkv_prep",
    "triton_gdn_recurrent_step",
]

_KERNEL_LOCK = threading.RLock()
_KERNELS: dict[str, Any] | None = None
_CUSTOM_OPS: dict[str, Any] | None = None
_TRIL_MASK_CACHE: dict[tuple[str, int], tp.Tensor] = {}
_WARMED_SIGS: set[tuple[Any, ...]] = set()


def _is_npu_tensor(t: Any) -> bool:
    return isinstance(t, tp.Tensor) and t.device.type == "npu"


def _dev_index(t: tp.Tensor) -> int:
    idx = getattr(t.device, "index", None)
    return 0 if idx is None or int(idx) < 0 else int(idx)


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _dtype_tag(dtype: Any) -> int:
    if dtype == tp.bfloat16:
        return 1
    if dtype == tp.float16:
        return 2
    return 0


def _tril_mask(c: int, device: Any) -> tp.Tensor:
    key = (str(device), c)
    mask = _TRIL_MASK_CACHE.get(key)
    if mask is None:
        with _KERNEL_LOCK:
            mask = _TRIL_MASK_CACHE.get(key)
            if mask is None:
                mask = tp.ones((c, c), dtype=tp.float32, device=device).tril()
                _TRIL_MASK_CACHE[key] = mask
    return mask


def _launch_triton(
    sig_key: tuple[Any, ...], dev_idx: int, launch_fn: Any
) -> None:
    """Launch a Triton-Ascend kernel bound to ``dev_idx`` with thread-safe JIT."""

    from .. import _stax_npu

    if sig_key in _WARMED_SIGS:
        with _stax_npu._NpuDeviceGuard(dev_idx):
            launch_fn()
        return
    with _KERNEL_LOCK:
        with _stax_npu._NpuDeviceGuard(dev_idx):
            launch_fn()
        _WARMED_SIGS.add(sig_key)


def triton_gdn_available() -> bool:
    """Return True when Ascend NPU is loaded and Triton-Ascend is usable."""

    from .. import _stax_npu, is_loaded

    return bool(is_loaded() and _stax_npu.is_triton_npu_available())


def _load_triton_kernels() -> dict[str, Any]:
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    with _KERNEL_LOCK:
        if _KERNELS is not None:
            return _KERNELS

        from .. import _stax_npu

        _stax_npu.register_stax_npu_backend(eager=True)

        import triton
        import triton.language as tl

        @triton.jit
        def _gdn_decay_fwd_kernel(g_ptr, out_ptr, C: tl.constexpr):
            pid = tl.program_id(0)
            offs = tl.arange(0, C)
            g = tl.load(g_ptr + pid * C + offs).to(tl.float32)
            diff = g[:, None] - g[None, :]
            mask = offs[:, None] >= offs[None, :]
            val = tl.where(mask, tl.exp(tl.minimum(diff, 0.0)), 0.0)
            tl.store(
                out_ptr + pid * (C * C) + offs[:, None] * C + offs[None, :],
                val,
            )

        @triton.jit
        def _gdn_decay_bwd_kernel(
            grad_ptr, decay_ptr, g_ptr, dg_ptr, C: tl.constexpr
        ):
            pid = tl.program_id(0)
            offs = tl.arange(0, C)
            g = tl.load(g_ptr + pid * C + offs).to(tl.float32)
            base = pid * (C * C) + offs[:, None] * C + offs[None, :]
            gd = tl.load(grad_ptr + base).to(tl.float32)
            dc = tl.load(decay_ptr + base).to(tl.float32)
            diff = g[:, None] - g[None, :]
            mask = (offs[:, None] >= offs[None, :]) & (diff <= 0.0)
            w = tl.where(mask, gd * dc, 0.0)
            dg = tl.sum(w, axis=1) - tl.sum(w, axis=0)
            tl.store(dg_ptr + pid * C + offs, dg)

        @triton.jit
        def _gdn_qkv_prep_fwd_kernel(
            conv_ptr,
            q_out_ptr,
            k_out_ptr,
            v_out_ptr,
            q_rstd_ptr,
            k_rstd_ptr,
            L,
            eps,
            NK: tl.constexpr,
            NV: tl.constexpr,
            D: tl.constexpr,
            REP: tl.constexpr,
            C_TOT: tl.constexpr,
            BLOCK_T: tl.constexpr,
            OUT_TAG: tl.constexpr,
        ):
            b = tl.program_id(0)
            hk = tl.program_id(1)
            t_blk = tl.program_id(2)
            offs_t = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
            offs_d = tl.arange(0, D)
            t_mask = offs_t < L

            base_in = b * L * C_TOT + offs_t[:, None] * C_TOT
            q_off = hk * D + offs_d[None, :]
            k_off = NK * D + hk * D + offs_d[None, :]

            q = tl.load(
                conv_ptr + base_in + q_off, mask=t_mask[:, None], other=0.0
            ).to(tl.float32)
            k = tl.load(
                conv_ptr + base_in + k_off, mask=t_mask[:, None], other=0.0
            ).to(tl.float32)
            qr = tl.rsqrt(tl.sum(q * q, axis=1) + eps)
            kr = tl.rsqrt(tl.sum(k * k, axis=1) + eps)
            r_off = (b * NK + hk) * L + offs_t
            tl.store(q_rstd_ptr + r_off, qr, mask=t_mask)
            tl.store(k_rstd_ptr + r_off, kr, mask=t_mask)

            q_norm = q * qr[:, None]
            k_norm = k * kr[:, None]
            if OUT_TAG == 1:
                q_out = q_norm.to(tl.bfloat16)
                k_out = k_norm.to(tl.bfloat16)
            elif OUT_TAG == 2:
                q_out = q_norm.to(tl.float16)
                k_out = k_norm.to(tl.float16)
            else:
                q_out = q_norm
                k_out = k_norm

            for r in range(REP):
                hv = hk * REP + r
                out_off = (
                    (b * NV + hv) * (L * D)
                    + offs_t[:, None] * D
                    + offs_d[None, :]
                )
                tl.store(q_out_ptr + out_off, q_out, mask=t_mask[:, None])
                tl.store(k_out_ptr + out_off, k_out, mask=t_mask[:, None])
                v_off = 2 * NK * D + hv * D + offs_d[None, :]
                v_raw = tl.load(
                    conv_ptr + base_in + v_off, mask=t_mask[:, None], other=0.0
                )
                if OUT_TAG == 1:
                    v_out = v_raw.to(tl.bfloat16)
                elif OUT_TAG == 2:
                    v_out = v_raw.to(tl.float16)
                else:
                    v_out = v_raw.to(tl.float32)
                tl.store(v_out_ptr + out_off, v_out, mask=t_mask[:, None])

        @triton.jit
        def _gdn_qkv_prep_bwd_kernel(
            dq_ptr,
            dk_ptr,
            dv_ptr,
            conv_ptr,
            q_rstd_ptr,
            k_rstd_ptr,
            dconv_ptr,
            L,
            NK: tl.constexpr,
            NV: tl.constexpr,
            D: tl.constexpr,
            REP: tl.constexpr,
            C_TOT: tl.constexpr,
            BLOCK_T: tl.constexpr,
            IN_TAG: tl.constexpr,
        ):
            b = tl.program_id(0)
            hk = tl.program_id(1)
            t_blk = tl.program_id(2)
            offs_t = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
            offs_d = tl.arange(0, D)
            t_mask = offs_t < L

            base_in = b * L * C_TOT + offs_t[:, None] * C_TOT
            dq_sum = tl.zeros((BLOCK_T, D), dtype=tl.float32)
            dk_sum = tl.zeros((BLOCK_T, D), dtype=tl.float32)

            for r in range(REP):
                hv = hk * REP + r
                h_off = (
                    (b * NV + hv) * (L * D)
                    + offs_t[:, None] * D
                    + offs_d[None, :]
                )
                dq_sum += tl.load(
                    dq_ptr + h_off, mask=t_mask[:, None], other=0.0
                ).to(tl.float32)
                dk_sum += tl.load(
                    dk_ptr + h_off, mask=t_mask[:, None], other=0.0
                ).to(tl.float32)
                dv = tl.load(dv_ptr + h_off, mask=t_mask[:, None], other=0.0)
                if IN_TAG == 1:
                    dv_out = dv.to(tl.bfloat16)
                elif IN_TAG == 2:
                    dv_out = dv.to(tl.float16)
                else:
                    dv_out = dv.to(tl.float32)
                v_off = 2 * NK * D + hv * D + offs_d[None, :]
                tl.store(
                    dconv_ptr + base_in + v_off, dv_out, mask=t_mask[:, None]
                )

            q_off = hk * D + offs_d[None, :]
            k_off = NK * D + hk * D + offs_d[None, :]
            q = tl.load(
                conv_ptr + base_in + q_off, mask=t_mask[:, None], other=0.0
            ).to(tl.float32)
            k = tl.load(
                conv_ptr + base_in + k_off, mask=t_mask[:, None], other=0.0
            ).to(tl.float32)
            r_off = (b * NK + hk) * L + offs_t
            qr = tl.load(q_rstd_ptr + r_off, mask=t_mask, other=0.0)
            kr = tl.load(k_rstd_ptr + r_off, mask=t_mask, other=0.0)

            q_dot = tl.sum(dq_sum * q, axis=1)
            k_dot = tl.sum(dk_sum * k, axis=1)
            dq_in = qr[:, None] * (dq_sum - q * (qr * qr * q_dot)[:, None])
            dk_in = kr[:, None] * (dk_sum - k * (kr * kr * k_dot)[:, None])

            if IN_TAG == 1:
                tl.store(
                    dconv_ptr + base_in + q_off,
                    dq_in.to(tl.bfloat16),
                    mask=t_mask[:, None],
                )
                tl.store(
                    dconv_ptr + base_in + k_off,
                    dk_in.to(tl.bfloat16),
                    mask=t_mask[:, None],
                )
            elif IN_TAG == 2:
                tl.store(
                    dconv_ptr + base_in + q_off,
                    dq_in.to(tl.float16),
                    mask=t_mask[:, None],
                )
                tl.store(
                    dconv_ptr + base_in + k_off,
                    dk_in.to(tl.float16),
                    mask=t_mask[:, None],
                )
            else:
                tl.store(
                    dconv_ptr + base_in + q_off, dq_in, mask=t_mask[:, None]
                )
                tl.store(
                    dconv_ptr + base_in + k_off, dk_in, mask=t_mask[:, None]
                )

        @triton.jit
        def _gated_rms_norm_fwd_kernel(
            core_ptr,
            z_ptr,
            w_ptr,
            out_ptr,
            rstd_ptr,
            N,
            eps,
            D: tl.constexpr,
            BLOCK_M: tl.constexpr,
            OUT_TAG: tl.constexpr,
            USE_SIGMOID: tl.constexpr,
        ):
            pid = tl.program_id(0)
            offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_d = tl.arange(0, D)
            m_mask = offs_m < N

            w = tl.load(w_ptr + offs_d).to(tl.float32)
            offs = offs_m[:, None] * D + offs_d[None, :]
            c = tl.load(core_ptr + offs, mask=m_mask[:, None], other=0.0).to(
                tl.float32
            )
            z = tl.load(z_ptr + offs, mask=m_mask[:, None], other=0.0).to(
                tl.float32
            )

            mean_sq = tl.sum(c * c, axis=1) / D
            rstd = tl.rsqrt(mean_sq + eps)
            tl.store(rstd_ptr + offs_m, rstd, mask=m_mask)
            nf = c * rstd[:, None] * w[None, :]
            sig_z = tl.sigmoid(z)
            gate = sig_z if USE_SIGMOID else (z * sig_z)
            y = nf * gate
            if OUT_TAG == 1:
                tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=m_mask[:, None])
            elif OUT_TAG == 2:
                tl.store(out_ptr + offs, y.to(tl.float16), mask=m_mask[:, None])
            else:
                tl.store(out_ptr + offs, y, mask=m_mask[:, None])

        @triton.jit
        def _gated_rms_norm_bwd_kernel(
            dy_ptr,
            core_ptr,
            z_ptr,
            w_ptr,
            rstd_ptr,
            dcore_ptr,
            dz_ptr,
            dw_part_ptr,
            N,
            D: tl.constexpr,
            BLOCK_M: tl.constexpr,
            CORE_TAG: tl.constexpr,
            Z_TAG: tl.constexpr,
            USE_SIGMOID: tl.constexpr,
            HAS_DW: tl.constexpr,
        ):
            pid = tl.program_id(0)
            num_progs = tl.num_programs(0)
            offs_d = tl.arange(0, D)
            w = tl.load(w_ptr + offs_d).to(tl.float32)
            dw_acc = tl.zeros((D,), dtype=tl.float32)

            row = pid * BLOCK_M
            stride = num_progs * BLOCK_M
            while row < N:
                offs_m = row + tl.arange(0, BLOCK_M)
                m_mask = offs_m < N
                offs = offs_m[:, None] * D + offs_d[None, :]
                dy = tl.load(dy_ptr + offs, mask=m_mask[:, None], other=0.0).to(
                    tl.float32
                )
                c = tl.load(core_ptr + offs, mask=m_mask[:, None], other=0.0).to(
                    tl.float32
                )
                z = tl.load(z_ptr + offs, mask=m_mask[:, None], other=0.0).to(
                    tl.float32
                )
                rstd = tl.load(rstd_ptr + offs_m, mask=m_mask, other=0.0)

                sig_z = tl.sigmoid(z)
                if USE_SIGMOID:
                    gate = sig_z
                    dgate = sig_z * (1.0 - sig_z)
                else:
                    gate = z * sig_z
                    dgate = sig_z * (1.0 + z * (1.0 - sig_z))

                c_hat = c * rstd[:, None]
                nf = c_hat * w[None, :]
                dz = dy * nf * dgate
                dnf = dy * gate
                if HAS_DW:
                    dw_acc += tl.sum(dnf * c_hat, axis=0)

                dnf_w = dnf * w[None, :]
                dot = tl.sum(dnf_w * c, axis=1) / D
                dc = rstd[:, None] * (dnf_w - c * (rstd * rstd * dot)[:, None])

                if CORE_TAG == 1:
                    tl.store(
                        dcore_ptr + offs, dc.to(tl.bfloat16), mask=m_mask[:, None]
                    )
                elif CORE_TAG == 2:
                    tl.store(
                        dcore_ptr + offs, dc.to(tl.float16), mask=m_mask[:, None]
                    )
                else:
                    tl.store(dcore_ptr + offs, dc, mask=m_mask[:, None])

                if Z_TAG == 1:
                    tl.store(
                        dz_ptr + offs, dz.to(tl.bfloat16), mask=m_mask[:, None]
                    )
                elif Z_TAG == 2:
                    tl.store(
                        dz_ptr + offs, dz.to(tl.float16), mask=m_mask[:, None]
                    )
                else:
                    tl.store(dz_ptr + offs, dz, mask=m_mask[:, None])
                row += stride

            if HAS_DW:
                tl.store(dw_part_ptr + pid * D + offs_d, dw_acc)

        @triton.jit
        def _gdn_recurrent_step_kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            ld_ptr,
            beta_ptr,
            state_in_ptr,
            out_ptr,
            state_out_ptr,
            scale,
            DK: tl.constexpr,
            DV: tl.constexpr,
            BLOCK_V: tl.constexpr,
        ):
            bh = tl.program_id(0)
            v_blk = tl.program_id(1)
            offs_k = tl.arange(0, DK)
            offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
            v_mask = offs_v < DV

            ld = tl.load(ld_ptr + bh).to(tl.float32)
            beta = tl.load(beta_ptr + bh).to(tl.float32)
            decay = tl.exp(ld)

            q = tl.load(q_ptr + bh * DK + offs_k).to(tl.float32)
            k = tl.load(k_ptr + bh * DK + offs_k).to(tl.float32)
            v = tl.load(v_ptr + bh * DV + offs_v, mask=v_mask, other=0.0).to(
                tl.float32
            )

            s_offs = bh * (DK * DV) + offs_k[:, None] * DV + offs_v[None, :]
            s = tl.load(
                state_in_ptr + s_offs, mask=v_mask[None, :], other=0.0
            ).to(tl.float32)

            s = s * decay
            mem = tl.sum(k[:, None] * s, axis=0)
            delta = (v - mem) * beta
            s = s + k[:, None] * delta[None, :]
            out = tl.sum((q * scale)[:, None] * s, axis=0)

            tl.store(state_out_ptr + s_offs, s, mask=v_mask[None, :])
            tl.store(out_ptr + bh * DV + offs_v, out, mask=v_mask)

        _KERNELS = {
            "triton": triton,
            "decay_fwd": _gdn_decay_fwd_kernel,
            "decay_bwd": _gdn_decay_bwd_kernel,
            "qkv_prep_fwd": _gdn_qkv_prep_fwd_kernel,
            "qkv_prep_bwd": _gdn_qkv_prep_bwd_kernel,
            "gated_rms_norm_fwd": _gated_rms_norm_fwd_kernel,
            "gated_rms_norm_bwd": _gated_rms_norm_bwd_kernel,
            "recurrent_step": _gdn_recurrent_step_kernel,
        }
        return _KERNELS


# ---------------------------------------------------------------------------
# 1. Chunk Decay (16 KiB UB fwd + 32 KiB UB bwd)
# ---------------------------------------------------------------------------


def triton_gdn_chunk_decay_fwd(g: tp.Tensor) -> tp.Tensor:
    """Compute ``exp(clamp_max(tril(g_i - g_j), 0)) * tril_mask`` on Ascend NPU."""

    c = int(g.shape[-1])
    if (
        _is_npu_tensor(g)
        and c in (16, 32, 64)
        and g.numel() > 0
        and triton_gdn_available()
    ):
        g_in = (g if g.dtype == tp.float32 else g.float()).contiguous()
        out = tp.empty((*g_in.shape, c), dtype=tp.float32, device=g_in.device)
        m = g_in.numel() // c
        ks = _load_triton_kernels()
        dev_idx = _dev_index(g_in)
        _launch_triton(
            ("decay_fwd", c),
            dev_idx,
            lambda: ks["decay_fwd"][(m,)](g_in, out, C=c),
        )
        return out if g.dtype == tp.float32 else out.to(g.dtype)

    mask = _tril_mask(c, g.device)
    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
    return diff.exp() * mask


def triton_gdn_chunk_decay_bwd(
    grad_decay: tp.Tensor, decay: tp.Tensor, g: tp.Tensor
) -> tp.Tensor:
    """Analytical backward of :func:`triton_gdn_chunk_decay_fwd`."""

    c = int(g.shape[-1])
    if (
        _is_npu_tensor(g)
        and c in (16, 32, 64)
        and g.numel() > 0
        and triton_gdn_available()
    ):
        gd = (
            grad_decay if grad_decay.dtype == tp.float32 else grad_decay.float()
        ).contiguous()
        dc = (
            decay if decay.dtype == tp.float32 else decay.float()
        ).contiguous()
        g_in = (g if g.dtype == tp.float32 else g.float()).contiguous()
        dg = tp.empty_like(g_in)
        m = g_in.numel() // c
        ks = _load_triton_kernels()
        dev_idx = _dev_index(g_in)
        _launch_triton(
            ("decay_bwd", c),
            dev_idx,
            lambda: ks["decay_bwd"][(m,)](gd, dc, g_in, dg, C=c),
        )
        return dg if g.dtype == tp.float32 else dg.to(g.dtype)

    mask = _tril_mask(c, g.device)
    w = grad_decay * decay * mask
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)
    w = tp.where(diff <= 0.0, w, tp.zeros((), dtype=w.dtype, device=w.device))
    return w.sum(dim=-1) - w.sum(dim=-2)


def _get_custom_ops() -> dict[str, Any]:
    global _CUSTOM_OPS
    if _CUSTOM_OPS is not None:
        return _CUSTOM_OPS
    with _KERNEL_LOCK:
        if _CUSTOM_OPS is not None:
            return _CUSTOM_OPS

        library = tp.library

        # ---- Chunk Decay custom op ----
        @library.custom_op("npu_gdn_triton::_decay_bwd", mutates_args=())
        def _decay_bwd_op(
            grad_decay: tp.Tensor, decay: tp.Tensor, g: tp.Tensor
        ) -> tp.Tensor:
            return triton_gdn_chunk_decay_bwd(grad_decay, decay, g)

        @_decay_bwd_op.register_fake
        def _(
            grad_decay: tp.Tensor, decay: tp.Tensor, g: tp.Tensor
        ) -> tp.Tensor:
            del grad_decay, decay
            return tp.empty_like(g)

        @library.custom_op("npu_gdn_triton::_decay_fwd", mutates_args=())
        def _decay_fwd_op(g: tp.Tensor) -> tp.Tensor:
            return triton_gdn_chunk_decay_fwd(g)

        @_decay_fwd_op.register_fake
        def _(g: tp.Tensor) -> tp.Tensor:
            return tp.empty((*g.shape, g.shape[-1]), dtype=g.dtype, device=g.device)

        def _decay_setup(ctx: Any, inputs: Any, output: Any) -> None:
            (g,) = inputs
            ctx.save_for_backward(output, g)

        def _decay_bwd(ctx: Any, grad_decay: Any) -> tuple[Any]:
            if grad_decay is None:
                return (None,)
            decay, g = ctx.saved_tensors
            return (_decay_bwd_op(grad_decay, decay, g),)

        _decay_fwd_op.register_autograd(_decay_bwd, setup_context=_decay_setup)

        # ---- QKV Prep custom op ----
        @library.custom_op("npu_gdn_triton::_qkv_prep_bwd", mutates_args=())
        def _qkv_prep_bwd_op(
            dq: tp.Tensor,
            dk: tp.Tensor,
            dv: tp.Tensor,
            conv_out: tp.Tensor,
            q_rstd: tp.Tensor,
            k_rstd: tp.Tensor,
            num_key_heads: int,
            num_value_heads: int,
            head_dim: int,
        ) -> tp.Tensor:
            b, tokens, c_tot = (int(d) for d in conv_out.shape)
            rep = num_value_heads // num_key_heads
            dconv = tp.empty_like(conv_out)
            ks = _load_triton_kernels()
            triton = ks["triton"]
            block_t = 32
            grid = (b, num_key_heads, triton.cdiv(tokens, block_t))
            dq_c = dq.contiguous()
            dk_c = dk.contiguous()
            dv_c = dv.contiguous()
            conv_c = conv_out.contiguous()
            qr_c = q_rstd.contiguous()
            kr_c = k_rstd.contiguous()
            in_tag = _dtype_tag(conv_out.dtype)
            dev_idx = _dev_index(conv_out)
            _launch_triton(
                (
                    "qkv_prep_bwd",
                    num_key_heads,
                    num_value_heads,
                    head_dim,
                    c_tot,
                    in_tag,
                    _dtype_tag(dq_c.dtype),
                ),
                dev_idx,
                lambda: ks["qkv_prep_bwd"][grid](
                    dq_c,
                    dk_c,
                    dv_c,
                    conv_c,
                    qr_c,
                    kr_c,
                    dconv,
                    tokens,
                    NK=num_key_heads,
                    NV=num_value_heads,
                    D=head_dim,
                    REP=rep,
                    C_TOT=c_tot,
                    BLOCK_T=block_t,
                    IN_TAG=in_tag,
                ),
            )
            return dconv

        @_qkv_prep_bwd_op.register_fake
        def _(
            dq: tp.Tensor,
            dk: tp.Tensor,
            dv: tp.Tensor,
            conv_out: tp.Tensor,
            q_rstd: tp.Tensor,
            k_rstd: tp.Tensor,
            num_key_heads: int,
            num_value_heads: int,
            head_dim: int,
        ) -> tp.Tensor:
            del dq, dk, dv, q_rstd, k_rstd, num_key_heads, num_value_heads, head_dim
            return tp.empty_like(conv_out)

        @library.custom_op("npu_gdn_triton::_qkv_prep_fwd", mutates_args=())
        def _qkv_prep_fwd_op(
            conv_out: tp.Tensor,
            num_key_heads: int,
            num_value_heads: int,
            head_dim: int,
            out_tag: int,
            eps: float,
        ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
            b, tokens, c_tot = (int(d) for d in conv_out.shape)
            rep = num_value_heads // num_key_heads
            out_dt = (
                tp.bfloat16
                if out_tag == 1
                else (tp.float16 if out_tag == 2 else tp.float32)
            )
            qo = tp.empty(
                (b, num_value_heads, tokens, head_dim),
                dtype=out_dt,
                device=conv_out.device,
            )
            ko = tp.empty(
                (b, num_value_heads, tokens, head_dim),
                dtype=out_dt,
                device=conv_out.device,
            )
            vo = tp.empty(
                (b, num_value_heads, tokens, head_dim),
                dtype=out_dt,
                device=conv_out.device,
            )
            q_rstd = tp.empty(
                (b, num_key_heads, tokens),
                dtype=tp.float32,
                device=conv_out.device,
            )
            k_rstd = tp.empty(
                (b, num_key_heads, tokens),
                dtype=tp.float32,
                device=conv_out.device,
            )
            ks = _load_triton_kernels()
            triton = ks["triton"]
            block_t = 32
            grid = (b, num_key_heads, triton.cdiv(tokens, block_t))
            conv_c = conv_out.contiguous()
            dev_idx = _dev_index(conv_out)
            _launch_triton(
                (
                    "qkv_prep_fwd",
                    num_key_heads,
                    num_value_heads,
                    head_dim,
                    c_tot,
                    out_tag,
                    _dtype_tag(conv_c.dtype),
                ),
                dev_idx,
                lambda: ks["qkv_prep_fwd"][grid](
                    conv_c,
                    qo,
                    ko,
                    vo,
                    q_rstd,
                    k_rstd,
                    tokens,
                    float(eps),
                    NK=num_key_heads,
                    NV=num_value_heads,
                    D=head_dim,
                    REP=rep,
                    C_TOT=c_tot,
                    BLOCK_T=block_t,
                    OUT_TAG=out_tag,
                ),
            )
            return (qo, ko, vo, q_rstd, k_rstd)

        @_qkv_prep_fwd_op.register_fake
        def _(
            conv_out: tp.Tensor,
            num_key_heads: int,
            num_value_heads: int,
            head_dim: int,
            out_tag: int,
            eps: float,
        ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
            del eps
            b, tokens, _ = conv_out.shape
            out_dt = (
                tp.bfloat16
                if out_tag == 1
                else (tp.float16 if out_tag == 2 else tp.float32)
            )
            return (
                tp.empty(
                    (b, num_value_heads, tokens, head_dim),
                    dtype=out_dt,
                    device=conv_out.device,
                ),
                tp.empty(
                    (b, num_value_heads, tokens, head_dim),
                    dtype=out_dt,
                    device=conv_out.device,
                ),
                tp.empty(
                    (b, num_value_heads, tokens, head_dim),
                    dtype=out_dt,
                    device=conv_out.device,
                ),
                tp.empty(
                    (b, num_key_heads, tokens),
                    dtype=tp.float32,
                    device=conv_out.device,
                ),
                tp.empty(
                    (b, num_key_heads, tokens),
                    dtype=tp.float32,
                    device=conv_out.device,
                ),
            )

        def _qkv_prep_setup(ctx: Any, inputs: Any, output: Any) -> None:
            conv_out, nk, nv, d, _out_tag, _eps = inputs
            _, _, _, q_rstd, k_rstd = output
            ctx.save_for_backward(conv_out, q_rstd, k_rstd)
            ctx.nk = int(nk)
            ctx.nv = int(nv)
            ctx.d = int(d)

        def _qkv_prep_bwd(
            ctx: Any,
            dq: Any,
            dk: Any,
            dv: Any,
            _dq_rstd: Any,
            _dk_rstd: Any,
        ) -> tuple[Any, ...]:
            conv_out, q_rstd, k_rstd = ctx.saved_tensors
            if dq is None and dk is None and dv is None:
                return (None, None, None, None, None, None)
            ref = dq if dq is not None else (dk if dk is not None else dv)
            if dq is None:
                dq = tp.zeros_like(ref)
            if dk is None:
                dk = tp.zeros_like(ref)
            if dv is None:
                dv = tp.zeros_like(ref)
            dconv = _qkv_prep_bwd_op(
                dq, dk, dv, conv_out, q_rstd, k_rstd, ctx.nk, ctx.nv, ctx.d
            )
            return (dconv, None, None, None, None, None)

        _qkv_prep_fwd_op.register_autograd(
            _qkv_prep_bwd, setup_context=_qkv_prep_setup
        )

        # ---- GatedRMSNorm custom op ----
        @library.custom_op("npu_gdn_triton::_gated_rms_norm_bwd", mutates_args=())
        def _gated_rms_norm_bwd_op(
            dy: tp.Tensor,
            core: tp.Tensor,
            z: tp.Tensor,
            weight: tp.Tensor,
            rstd: tp.Tensor,
            use_sigmoid: bool,
            need_dw: bool,
        ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
            d = int(core.shape[-1])
            n_rows = core.numel() // d
            dy_c = dy.contiguous()
            c_c = core.contiguous()
            z_c = z.contiguous()
            w_c = weight.contiguous()
            r_c = rstd.contiguous()
            dc = tp.empty_like(c_c)
            dz = tp.empty_like(z_c)
            n_progs = min(96, max(1, (n_rows + 31) // 32))
            dw_part = tp.empty(
                (n_progs if need_dw else 1, d),
                dtype=tp.float32,
                device=core.device,
            )
            ks = _load_triton_kernels()
            core_tag = _dtype_tag(c_c.dtype)
            z_tag = _dtype_tag(z_c.dtype)
            dev_idx = _dev_index(core)
            _launch_triton(
                (
                    "gated_rms_norm_bwd",
                    d,
                    core_tag,
                    z_tag,
                    _dtype_tag(dy_c.dtype),
                    _dtype_tag(w_c.dtype),
                    bool(use_sigmoid),
                    bool(need_dw),
                ),
                dev_idx,
                lambda: ks["gated_rms_norm_bwd"][(n_progs,)](
                    dy_c,
                    c_c,
                    z_c,
                    w_c,
                    r_c,
                    dc,
                    dz,
                    dw_part,
                    n_rows,
                    D=d,
                    BLOCK_M=32,
                    CORE_TAG=core_tag,
                    Z_TAG=z_tag,
                    USE_SIGMOID=bool(use_sigmoid),
                    HAS_DW=bool(need_dw),
                ),
            )
            if need_dw:
                dw = dw_part.sum(dim=0)
                if dw.dtype != weight.dtype:
                    dw = dw.to(weight.dtype)
            else:
                dw = tp.zeros_like(weight)
            return (dc, dz, dw)

        @_gated_rms_norm_bwd_op.register_fake
        def _(
            dy: tp.Tensor,
            core: tp.Tensor,
            z: tp.Tensor,
            weight: tp.Tensor,
            rstd: tp.Tensor,
            use_sigmoid: bool,
            need_dw: bool,
        ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
            del dy, rstd, use_sigmoid, need_dw
            return (tp.empty_like(core), tp.empty_like(z), tp.empty_like(weight))

        @library.custom_op("npu_gdn_triton::_gated_rms_norm_fwd", mutates_args=())
        def _gated_rms_norm_fwd_op(
            core: tp.Tensor,
            z: tp.Tensor,
            weight: tp.Tensor,
            eps: float,
            out_tag: int,
            use_sigmoid: bool,
            need_dw: bool,
        ) -> tuple[tp.Tensor, tp.Tensor]:
            del need_dw
            d = int(core.shape[-1])
            n_rows = core.numel() // d
            out_dt = (
                tp.bfloat16
                if out_tag == 1
                else (tp.float16 if out_tag == 2 else tp.float32)
            )
            out = tp.empty(core.shape, dtype=out_dt, device=core.device)
            rstd = tp.empty((n_rows,), dtype=tp.float32, device=core.device)
            ks = _load_triton_kernels()
            triton = ks["triton"]
            block_m = 32
            grid = (triton.cdiv(n_rows, block_m),)
            c_c = core.contiguous()
            z_c = z.contiguous()
            w_c = weight.contiguous()
            dev_idx = _dev_index(core)
            _launch_triton(
                (
                    "gated_rms_norm_fwd",
                    d,
                    out_tag,
                    _dtype_tag(c_c.dtype),
                    _dtype_tag(z_c.dtype),
                    _dtype_tag(w_c.dtype),
                    bool(use_sigmoid),
                ),
                dev_idx,
                lambda: ks["gated_rms_norm_fwd"][grid](
                    c_c,
                    z_c,
                    w_c,
                    out,
                    rstd,
                    n_rows,
                    float(eps),
                    D=d,
                    BLOCK_M=block_m,
                    OUT_TAG=out_tag,
                    USE_SIGMOID=bool(use_sigmoid),
                ),
            )
            return (out, rstd)

        @_gated_rms_norm_fwd_op.register_fake
        def _(
            core: tp.Tensor,
            z: tp.Tensor,
            weight: tp.Tensor,
            eps: float,
            out_tag: int,
            use_sigmoid: bool,
            need_dw: bool,
        ) -> tuple[tp.Tensor, tp.Tensor]:
            del z, weight, eps, use_sigmoid, need_dw
            d = int(core.shape[-1])
            n_rows = core.numel() // d
            out_dt = (
                tp.bfloat16
                if out_tag == 1
                else (tp.float16 if out_tag == 2 else tp.float32)
            )
            return (
                tp.empty(core.shape, dtype=out_dt, device=core.device),
                tp.empty((n_rows,), dtype=tp.float32, device=core.device),
            )

        def _gated_norm_setup(ctx: Any, inputs: Any, output: Any) -> None:
            core, z, weight, _eps, _out_tag, use_sigmoid, need_dw = inputs
            _, rstd = output
            ctx.save_for_backward(core, z, weight, rstd)
            ctx.use_sigmoid = bool(use_sigmoid)
            ctx.need_dw = bool(need_dw)

        def _gated_norm_bwd(
            ctx: Any, grad_out: Any, _grad_rstd: Any
        ) -> tuple[Any, ...]:
            if grad_out is None:
                return (None, None, None, None, None, None, None)
            core, z, weight, rstd = ctx.saved_tensors
            need_dw = bool(ctx.need_dw and getattr(weight, "requires_grad", False))
            dc, dz, dw = _gated_rms_norm_bwd_op(
                grad_out, core, z, weight, rstd, ctx.use_sigmoid, need_dw
            )
            return (
                dc,
                dz,
                dw if need_dw else None,
                None,
                None,
                None,
                None,
            )

        _gated_rms_norm_fwd_op.register_autograd(
            _gated_norm_bwd, setup_context=_gated_norm_setup
        )

        _CUSTOM_OPS = {
            "decay": _decay_fwd_op,
            "qkv_prep": _qkv_prep_fwd_op,
            "gated_rms_norm": _gated_rms_norm_fwd_op,
        }
        return _CUSTOM_OPS


def triton_gdn_chunk_decay(g: tp.Tensor) -> tp.Tensor:
    """Autograd-aware fused Triton-Ascend 3.6 chunk decay matrix."""

    c = int(g.shape[-1])
    if (
        _is_npu_tensor(g)
        and c in (16, 32, 64)
        and g.numel() > 0
        and triton_gdn_available()
    ):
        return _get_custom_ops()["decay"](g)
    mask = _tril_mask(c, g.device)
    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
    return diff.exp() * mask


def triton_gdn_qkv_prep(
    conv_out: tp.Tensor,
    num_key_heads: int,
    num_value_heads: int,
    head_dim: int,
    *,
    out_dtype: Any = None,
    eps: float = 1e-6,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    """Fused split + FP32 L2-norm(q, k) + head-repeat + transpose ``[B, H_v, L, D]``.

    Supports autograd (analytical backward fused into a single Triton-Ascend
    kernel) and falls back cleanly to eager ops on non-NPU or unsupported dims.
    """

    target_dt = conv_out.dtype if out_dtype is None else out_dtype
    c_expected = (2 * num_key_heads + num_value_heads) * head_dim
    if (
        _is_npu_tensor(conv_out)
        and conv_out.dim() == 3
        and int(conv_out.shape[2]) == c_expected
        and num_key_heads > 0
        and num_value_heads >= num_key_heads
        and (num_value_heads % num_key_heads) == 0
        and _is_pow2(head_dim)
        and head_dim <= 256
        and int(conv_out.shape[0]) > 0
        and int(conv_out.shape[1]) > 0
        and conv_out.dtype in (tp.bfloat16, tp.float16, tp.float32)
        and target_dt in (tp.bfloat16, tp.float16, tp.float32)
        and triton_gdn_available()
    ):
        qo, ko, vo, _, _ = _get_custom_ops()["qkv_prep"](
            conv_out,
            int(num_key_heads),
            int(num_value_heads),
            int(head_dim),
            _dtype_tag(target_dt),
            float(eps),
        )
        return qo, ko, vo

    batch, seq_len, _ = (int(d) for d in conv_out.shape)
    key_width = num_key_heads * head_dim
    val_width = num_value_heads * head_dim
    rep = num_value_heads // num_key_heads
    q, k, v = conv_out.split((key_width, key_width, val_width), dim=-1)
    q = q.reshape(batch, seq_len, num_key_heads, head_dim).float()
    k = k.reshape(batch, seq_len, num_key_heads, head_dim).float()
    v = v.reshape(batch, seq_len, num_value_heads, head_dim)
    q = q * tp.rsqrt(q.square().sum(dim=-1, keepdim=True) + eps)
    k = k * tp.rsqrt(k.square().sum(dim=-1, keepdim=True) + eps)
    q_h = q.transpose(1, 2)
    k_h = k.transpose(1, 2)
    if rep > 1:
        q_h = (
            q_h.unsqueeze(2)
            .expand(batch, num_key_heads, rep, seq_len, head_dim)
            .reshape(batch, num_value_heads, seq_len, head_dim)
        )
        k_h = (
            k_h.unsqueeze(2)
            .expand(batch, num_key_heads, rep, seq_len, head_dim)
            .reshape(batch, num_value_heads, seq_len, head_dim)
        )
    v_h = v.transpose(1, 2)
    if q_h.dtype != target_dt:
        q_h = q_h.to(target_dt)
    if k_h.dtype != target_dt:
        k_h = k_h.to(target_dt)
    if v_h.dtype != target_dt:
        v_h = v_h.to(target_dt)
    return q_h, k_h, v_h


def triton_gdn_gated_rms_norm(
    core: tp.Tensor,
    z: tp.Tensor,
    weight: tp.Tensor,
    eps: float = 1e-6,
    *,
    gate_type: str = "silu",
    out_dtype: Any = None,
) -> tp.Tensor:
    """Fused FP32 RMSNorm(core) * silu/sigmoid(z) -> ``out_dtype`` with autograd."""

    target_dt = z.dtype if out_dtype is None else out_dtype
    z_aligned = z.reshape(core.shape) if z.shape != core.shape else z
    d = int(core.shape[-1])
    use_sigmoid = str(gate_type).lower() == "sigmoid"

    if (
        _is_npu_tensor(core)
        and _is_npu_tensor(z_aligned)
        and _is_npu_tensor(weight)
        and weight.dim() == 1
        and int(weight.shape[0]) == d
        and _is_pow2(d)
        and d <= 512
        and core.numel() > 0
        and core.dtype in (tp.bfloat16, tp.float16, tp.float32)
        and z_aligned.dtype in (tp.bfloat16, tp.float16, tp.float32)
        and target_dt in (tp.bfloat16, tp.float16, tp.float32)
        and triton_gdn_available()
    ):
        out, _ = _get_custom_ops()["gated_rms_norm"](
            core,
            z_aligned,
            weight,
            float(eps),
            _dtype_tag(target_dt),
            use_sigmoid,
            bool(getattr(weight, "requires_grad", False)),
        )
        return out

    nf = F.rms_norm(
        core if core.dtype == tp.float32 else core.float(),
        (d,),
        weight if weight.dtype == tp.float32 else weight.float(),
        eps,
    )
    zf = z_aligned if z_aligned.dtype == tp.float32 else z_aligned.float()
    z_act = tp.sigmoid(zf) if use_sigmoid else F.silu(zf)
    out = nf * z_act
    return out if out.dtype == target_dt else out.to(target_dt)


def triton_gdn_recurrent_step(
    qt: tp.Tensor,
    kt: tp.Tensor,
    vt: tp.Tensor,
    log_decay_t: tp.Tensor,
    beta_t: tp.Tensor,
    state: tp.Tensor,
    scale: float,
    *,
    inplace: bool = False,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Single-pass 16 KiB UB O(1) decode GDN step (ACLGraph-capturable)."""

    needs_grad = tp.is_grad_enabled() and any(
        getattr(t, "requires_grad", False)
        for t in (qt, kt, vt, log_decay_t, beta_t, state)
    )
    if (
        not needs_grad
        and _is_npu_tensor(qt)
        and _is_npu_tensor(state)
        and qt.dim() == 3
        and state.dim() == 4
        and triton_gdn_available()
    ):
        b, h, dk = (int(d) for d in qt.shape)
        dv = int(vt.shape[-1])
        if (
            b > 0
            and h > 0
            and _is_pow2(dk)
            and dk <= 256
            and dv > 0
            and state.shape == (b, h, dk, dv)
        ):
            out = tp.empty((b, h, dv), dtype=tp.float32, device=qt.device)
            st_c = state if state.is_contiguous() else state.contiguous()
            new_state = (
                st_c
                if (inplace and st_c.dtype == tp.float32)
                else tp.empty(
                    (b, h, dk, dv), dtype=tp.float32, device=qt.device
                )
            )
            ks = _load_triton_kernels()
            triton = ks["triton"]
            block_v = 32 if dv >= 32 else max(16, 1 << (dv - 1).bit_length())
            grid = (b * h, triton.cdiv(dv, block_v))
            q_c = qt.contiguous()
            k_c = kt.contiguous()
            v_c = vt.contiguous()
            ld_c = log_decay_t.contiguous()
            b_c = beta_t.contiguous()
            dev_idx = _dev_index(qt)
            _launch_triton(
                (
                    "recurrent_step",
                    dk,
                    dv,
                    block_v,
                    _dtype_tag(q_c.dtype),
                    _dtype_tag(st_c.dtype),
                ),
                dev_idx,
                lambda: ks["recurrent_step"][grid](
                    q_c,
                    k_c,
                    v_c,
                    ld_c,
                    b_c,
                    st_c,
                    out,
                    new_state,
                    float(scale),
                    DK=dk,
                    DV=dv,
                    BLOCK_V=block_v,
                ),
            )
            return out, new_state

    decay = tp.exp(log_decay_t)
    s = state * decay[:, :, None, None]
    mem = tp.matmul(kt.unsqueeze(-2), s).squeeze(-2)
    delta = (vt - mem) * beta_t.unsqueeze(-1)
    s = s + kt.unsqueeze(-1) * delta.unsqueeze(-2)
    out_t = tp.matmul((qt * float(scale)).unsqueeze(-2), s).squeeze(-2)
    return out_t, s
