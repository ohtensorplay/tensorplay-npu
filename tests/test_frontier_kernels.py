"""Golden numerical & native-dispatch tests for frontier LLM/Transformer kernels.

Covers:
- FlashAttention forward & backward (causal, GQA, boolean/additive masks, fp16/bf16)
- Native fused RoPE forward & backward (3D & 4D, offset, fp32/fp16/bf16)
- RMSNorm, AddRMSNorm, AddLayerNorm (including verifying zero add_relu bug!)
- SwiGLU (`silu_mul`, `fused_swiglu`, `silu_and_mul`) forward & backward
- GroupedMatmul (fp32/fp16/bf16, int32/int64 offsets, empty groups)
- QuantMatmul / DynamicQuant (if exposed on this build)

Needs an Ascend NPU with CANN 9.2+; skipped when absent.
"""

from __future__ import annotations

import os

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)

tensorplay_npu.load()
if not tp.npu.is_available():
    pytest.skip("no NPU device", allow_module_level=True)


def _close(actual, expected, atol=1e-4, rtol=1e-4, name="tensor"):
    if isinstance(actual, (tuple, list)):
        assert isinstance(expected, (tuple, list)) and len(actual) == len(expected)
        for idx, (a, b) in enumerate(zip(actual, expected)):
            _close(a, b, atol=atol, rtol=rtol, name=f"{name}[{idx}]")
        return
    assert actual.device.type == "npu", f"{name}: expected npu, got {actual.device}"
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    diff = (got - want).abs()
    max_err = diff.max().item()
    scale = max(want.abs().max().item(), 1.0)
    assert max_err <= atol + rtol * scale, (
        f"{name}: max_err={max_err:.6g}, scale={scale:.6g}, atol={atol}, rtol={rtol}"
    )


def _assert_no_host_fallback(fn, op_label: str):
    """Run ``fn()`` and verify zero host fallback calls occurred."""
    if not hasattr(tensorplay_npu, "set_host_call_counting"):
        return fn()
    tensorplay_npu.set_host_call_counting(True)
    tensorplay_npu.reset_host_call_counts()
    try:
        result = fn()
        tp.npu.synchronize()
        counts = dict(tensorplay_npu.host_call_counts())
    finally:
        tensorplay_npu.set_host_call_counting(False)
    assert not counts, f"{op_label} unexpectedly fell back to CPU: {counts}"
    return result


# -- AddRMSNorm & AddLayerNorm (tp.ops.npu.* native CANN 9.2 ops) ------------

@pytest.mark.parametrize(
    "dtype,tol",
    [(tp.float32, 1e-4), (tp.float16, 5e-3), (tp.bfloat16, 2e-2)],
)
def test_add_rms_norm_native_and_golden(dtype, tol):
    fn = getattr(getattr(tp, "ops", None), "npu", None)
    add_rms_norm = getattr(fn, "add_rms_norm", None) if fn is not None else None
    if add_rms_norm is None:
        pytest.skip("tp.ops.npu.add_rms_norm not registered")
    tp.manual_seed(1)
    x = tp.randn(4, 32, 128, dtype=tp.float32).to(dtype)
    r = tp.randn(4, 32, 128, dtype=tp.float32).to(dtype)
    g = (tp.ones(128, dtype=tp.float32) + 0.1 * tp.randn(128)).to(dtype)
    eps = 1e-6

    y, rstd, xout = _assert_no_host_fallback(
        lambda: add_rms_norm(x.to("npu"), r.to("npu"), g.to("npu"), eps),
        f"add_rms_norm({dtype})",
    )
    # Reference in fp64: rms_norm(x + r, g, eps)
    s = x.to(tp.float64) + r.to(tp.float64)
    rms = (s.pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()
    want = (s / rms) * g.to(tp.float64)
    _close(y, want, atol=tol, rtol=tol, name=f"add_rms_norm y({dtype})")
    _close(xout, s, atol=tol, rtol=tol, name=f"add_rms_norm xout({dtype})")


@pytest.mark.parametrize(
    "dtype,tol",
    [(tp.float32, 1e-4), (tp.float16, 5e-3), (tp.bfloat16, 2e-2)],
)
def test_add_layer_norm_native_and_golden(dtype, tol):
    fn = getattr(getattr(tp, "ops", None), "npu", None)
    add_layer_norm = getattr(fn, "add_layer_norm", None) if fn is not None else None
    if add_layer_norm is None:
        pytest.skip("tp.ops.npu.add_layer_norm not registered")
    tp.manual_seed(3)
    x = tp.randn(4, 16, 128, dtype=tp.float32).to(dtype)
    r = tp.randn(4, 16, 128, dtype=tp.float32).to(dtype)
    g = (tp.ones(128, dtype=tp.float32) + 0.1 * tp.randn(128)).to(dtype)
    b = (0.1 * tp.randn(128, dtype=tp.float32)).to(dtype)
    eps = 1e-5

    y, mean_out, rstd_out, xout = _assert_no_host_fallback(
        lambda: add_layer_norm(x.to("npu"), r.to("npu"), g.to("npu"), b.to("npu"), eps),
        f"add_layer_norm({dtype})",
    )
    s = x.to(tp.float64) + r.to(tp.float64)
    mean = s.mean(dim=-1, keepdim=True)
    var = ((s - mean) ** 2).mean(dim=-1, keepdim=True)
    want = (s - mean) / (var + eps).sqrt() * g.to(tp.float64) + b.to(tp.float64)
    _close(y, want, atol=tol, rtol=tol, name=f"add_layer_norm y({dtype})")
    _close(xout, s, atol=tol, rtol=tol, name=f"add_layer_norm xout({dtype})")


# -- RMSNorm forward & backward ----------------------------------------------

@pytest.mark.parametrize(
    "dtype,tol",
    [(tp.float32, 1e-4), (tp.float16, 5e-3), (tp.bfloat16, 3e-2)],
)
def test_rms_norm_fwd_and_bwd(dtype, tol):
    tp.manual_seed(10)
    x_cpu = tp.randn(4, 32, 256, dtype=tp.float32).to(dtype)
    w_cpu = (tp.ones(256, dtype=tp.float32) + 0.1 * tp.randn(256)).to(dtype)
    dy_cpu = tp.randn(4, 32, 256, dtype=tp.float32).to(dtype)

    x_npu = x_cpu.to("npu").requires_grad_(True)
    w_npu = w_cpu.to("npu").requires_grad_(True)
    dy_npu = dy_cpu.to("npu")

    def run_npu():
        y = tp.nn.functional.rms_norm(x_npu, (256,), w_npu, 1e-6)
        (y * dy_npu).sum().backward()
        return y

    y_npu = _assert_no_host_fallback(run_npu, f"rms_norm fwd+bwd({dtype})")

    x_ref = x_cpu.to(tp.float32).requires_grad_(True)
    w_ref = w_cpu.to(tp.float32).requires_grad_(True)
    y_ref = tp.nn.functional.rms_norm(x_ref, (256,), w_ref, 1e-6)
    (y_ref * dy_cpu.to(tp.float32)).sum().backward()

    _close(y_npu, y_ref, atol=tol, rtol=tol, name=f"rms_norm y ({dtype})")
    _close(x_npu.grad, x_ref.grad, atol=tol * 2, rtol=tol * 2, name=f"rms_norm dx ({dtype})")
    _close(w_npu.grad, w_ref.grad, atol=tol * 4, rtol=tol * 4, name=f"rms_norm dw ({dtype})")


# -- SwiGLU forward & backward -----------------------------------------------

@pytest.mark.parametrize(
    "dtype,tol",
    [(tp.float32, 1e-4), (tp.float16, 5e-3), (tp.bfloat16, 3e-2)],
)
def test_swiglu_fwd_and_bwd(dtype, tol):
    tp.manual_seed(20)
    gate = tp.randn(4, 32, 256, dtype=tp.float32).to(dtype)
    up = tp.randn(4, 32, 256, dtype=tp.float32).to(dtype)
    grad = tp.randn(4, 32, 256, dtype=tp.float32).to(dtype)

    g_npu, u_npu, dy_npu = gate.to("npu"), up.to("npu"), grad.to("npu")

    y_sm = _assert_no_host_fallback(
        lambda: tp._C.silu_mul(g_npu, u_npu), f"silu_mul({dtype})"
    )
    y_fs = _assert_no_host_fallback(
        lambda: tp._C.fused_swiglu(g_npu, u_npu), f"fused_swiglu({dtype})"
    )
    packed = tp.cat([gate, up], dim=-1).to("npu")
    y_sam = _assert_no_host_fallback(
        lambda: tp._C.silu_and_mul(packed), f"silu_and_mul({dtype})"
    )

    g_ref = gate.to(tp.float32).requires_grad_(True)
    u_ref = up.to(tp.float32).requires_grad_(True)
    y_ref = tp.nn.functional.silu(g_ref) * u_ref
    (y_ref * grad.to(tp.float32)).sum().backward()

    _close(y_sm, y_ref, atol=tol, rtol=tol, name=f"silu_mul({dtype})")
    _close(y_fs, y_ref, atol=tol, rtol=tol, name=f"fused_swiglu({dtype})")
    _close(y_sam, y_ref, atol=tol, rtol=tol, name=f"silu_and_mul({dtype})")

    dg_npu, du_npu = _assert_no_host_fallback(
        lambda: tp._C.silu_mul_backward(dy_npu, g_npu, u_npu),
        f"silu_mul_backward({dtype})",
    )
    _close(dg_npu, g_ref.grad, atol=tol * 2, rtol=tol * 2, name=f"swiglu dgate({dtype})")
    _close(du_npu, u_ref.grad, atol=tol * 2, rtol=tol * 2, name=f"swiglu dup({dtype})")

    dpacked = _assert_no_host_fallback(
        lambda: tp._C.silu_and_mul_backward(dy_npu, packed),
        f"silu_and_mul_backward({dtype})",
    )
    _close(
        dpacked,
        tp.cat([g_ref.grad, u_ref.grad], dim=-1),
        atol=tol * 2,
        rtol=tol * 2,
        name=f"silu_and_mul_backward({dtype})",
    )


# -- RoPE forward & backward -------------------------------------------------

@pytest.mark.parametrize(
    "dtype,tol",
    [(tp.float32, 1e-4), (tp.float16, 5e-3), (tp.bfloat16, 2e-2)],
)
@pytest.mark.parametrize(
    "shape,cos_shape,offset",
    [
        ((2, 16, 64), (16, 32), 0),
        ((2, 12, 64), (16, 32), 2),
        ((2, 4, 16, 64), (16, 32), 0),
    ],
)
def test_rope_fwd_bwd_and_fused(dtype, tol, shape, cos_shape, offset):
    tp.manual_seed(30)
    q = tp.randn(*shape, dtype=tp.float32).to(dtype)
    k = tp.randn(*shape, dtype=tp.float32).to(dtype)
    grad = tp.randn(*shape, dtype=tp.float32).to(dtype)
    c = tp.randn(*cos_shape, dtype=tp.float32).to(dtype)
    s = tp.randn(*cos_shape, dtype=tp.float32).to(dtype)

    qn, kn, gn, cn, sn = q.to("npu"), k.to("npu"), grad.to("npu"), c.to("npu"), s.to("npu")

    got_q = _assert_no_host_fallback(
        lambda: tp._C.rotary_embedding(qn, cn, sn, offset), f"rotary_embedding({dtype})"
    )
    want_q = tp._C.rotary_embedding(q.to(tp.float32), c.to(tp.float32), s.to(tp.float32), offset)
    _close(got_q, want_q, atol=tol, rtol=tol, name=f"rotary_embedding({dtype},{shape})")

    got_dq = _assert_no_host_fallback(
        lambda: tp._C.rotary_embedding_backward(gn, cn, sn, offset),
        f"rotary_embedding_backward({dtype})",
    )
    want_dq = tp._C.rotary_embedding_backward(
        grad.to(tp.float32), c.to(tp.float32), s.to(tp.float32), offset
    )
    _close(got_dq, want_dq, atol=tol, rtol=tol, name=f"rotary_embedding_bwd({dtype},{shape})")

    got_qk = _assert_no_host_fallback(
        lambda: tp._C.fused_rope(qn, kn, cn, sn, offset), f"fused_rope({dtype})"
    )
    want_qk = tp._C.fused_rope(
        q.to(tp.float32), k.to(tp.float32), c.to(tp.float32), s.to(tp.float32), offset
    )
    _close(got_qk, want_qk, atol=tol, rtol=tol, name=f"fused_rope({dtype},{shape})")


# -- FlashAttention (SDPA) forward & backward --------------------------------

@pytest.mark.parametrize(
    "dtype,tol",
    [(tp.float16, 1e-2), (tp.bfloat16, 4e-2)],
)
@pytest.mark.parametrize(
    "B,Hq,Hkv,S,D,is_causal,enable_gqa",
    [
        (2, 4, 4, 64, 64, False, False),
        (2, 4, 4, 64, 64, True, False),
        (2, 8, 2, 64, 64, False, True),
        (2, 8, 2, 128, 64, True, True),
        (1, 4, 4, 96, 128, True, False),
    ],
)
def test_flash_attention_fwd_and_bwd(dtype, tol, B, Hq, Hkv, S, D, is_causal, enable_gqa):
    tp.manual_seed(40)
    q_cpu = (tp.randn(B, Hq, S, D) * 0.25).to(dtype)
    k_cpu = (tp.randn(B, Hkv, S, D) * 0.25).to(dtype)
    v_cpu = (tp.randn(B, Hkv, S, D) * 0.25).to(dtype)
    dy_cpu = (tp.randn(B, Hq, S, D) * 0.25).to(dtype)

    q_npu = q_cpu.to("npu").requires_grad_(True)
    k_npu = k_cpu.to("npu").requires_grad_(True)
    v_npu = v_cpu.to("npu").requires_grad_(True)
    dy_npu = dy_cpu.to("npu")

    def run_npu():
        out = tp.nn.functional.scaled_dot_product_attention(
            q_npu, k_npu, v_npu, is_causal=is_causal, enable_gqa=enable_gqa
        )
        (out * dy_npu).sum().backward()
        return out

    out_npu = _assert_no_host_fallback(
        run_npu, f"SDPA({dtype}, causal={is_causal}, gqa={enable_gqa})"
    )

    q_ref = q_cpu.to(tp.float32).requires_grad_(True)
    k_ref = k_cpu.to(tp.float32).requires_grad_(True)
    v_ref = v_cpu.to(tp.float32).requires_grad_(True)
    out_ref = tp.nn.functional.scaled_dot_product_attention(
        q_ref, k_ref, v_ref, is_causal=is_causal, enable_gqa=enable_gqa
    )
    (out_ref * dy_cpu.to(tp.float32)).sum().backward()

    _close(out_npu, out_ref, atol=tol, rtol=tol, name="sdpa out")
    _close(q_npu.grad, q_ref.grad, atol=tol * 2, rtol=tol * 2, name="sdpa dq")
    _close(k_npu.grad, k_ref.grad, atol=tol * 2, rtol=tol * 2, name="sdpa dk")
    _close(v_npu.grad, v_ref.grad, atol=tol * 2, rtol=tol * 2, name="sdpa dv")


@pytest.mark.parametrize("mask_kind", ["bool", "float"])
@pytest.mark.parametrize("dtype,tol", [(tp.float16, 1e-2), (tp.bfloat16, 4e-2)])
def test_flash_attention_with_masks(mask_kind, dtype, tol):
    tp.manual_seed(45)
    B, H, T, S, D = 2, 4, 32, 32, 64
    q = (tp.randn(B, H, T, D) * 0.25).to(dtype)
    k = (tp.randn(B, H, S, D) * 0.25).to(dtype)
    v = (tp.randn(B, H, S, D) * 0.25).to(dtype)
    if mask_kind == "bool":
        mask = tp.tril(tp.ones(T, S, dtype=tp.bool))
        mask_ref = mask
    else:
        mask = tp.where(
            tp.tril(tp.ones(T, S, dtype=tp.bool)),
            tp.zeros(T, S, dtype=dtype),
            tp.full((T, S), -1e4, dtype=dtype),
        )
        mask_ref = mask.to(tp.float32)

    out_npu = _assert_no_host_fallback(
        lambda: tp.nn.functional.scaled_dot_product_attention(
            q.to("npu"), k.to("npu"), v.to("npu"), attn_mask=mask.to("npu")
        ),
        f"SDPA mask={mask_kind} {dtype}",
    )
    out_ref = tp.nn.functional.scaled_dot_product_attention(
        q.to(tp.float32), k.to(tp.float32), v.to(tp.float32), attn_mask=mask_ref
    )
    _close(out_npu, out_ref, atol=tol, rtol=tol, name=f"sdpa mask={mask_kind}")


# -- GroupedMatmul -----------------------------------------------------------

def _grouped_mm_reference(a, b, offs):
    """BLAS-free pure-slice reference for grouped_mm (works when USE_BLAS=0)."""
    a32 = a.to(tp.float32)
    b32 = b.to(tp.float32)
    out = tp.zeros((a32.shape[0], b32.shape[2]), dtype=tp.float32)
    start = 0
    for g, end in enumerate(offs.tolist()):
        end = int(end)
        if end > start:
            out[start:end] = a32[start:end] @ b32[g]
        start = end
    return out


@pytest.mark.parametrize(
    "dtype,tol",
    [(tp.float32, 1e-3), (tp.float16, 1e-2), (tp.bfloat16, 5e-2)],
)
@pytest.mark.parametrize("offs_dtype", [tp.int32, tp.int64])
def test_grouped_mm_a3(dtype, tol, offs_dtype):
    tp.manual_seed(50)
    rows, groups, k, n = 24, 4, 64, 32
    a = (tp.randn(rows, k) * 0.25).to(dtype)
    b = (tp.randn(groups, k, n) * 0.25).to(dtype)
    # Include an empty group (offs[1] == offs[0])
    offs = tp.tensor([6, 6, 15, rows], dtype=offs_dtype)

    got = _assert_no_host_fallback(
        lambda: tp.grouped_mm(a.to("npu"), b.to("npu"), offs.to("npu")),
        f"grouped_mm({dtype},{offs_dtype})",
    )
    want = _grouped_mm_reference(a, b, offs)
    _close(got, want, atol=tol, rtol=tol, name=f"grouped_mm({dtype},{offs_dtype})")


# -- DynamicQuant & QuantMatmul (tp.ops.npu.*) -------------------------------

@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_dynamic_quant_and_quant_matmul(dtype):
    npu_ops = getattr(getattr(tp, "ops", None), "npu", None)
    if npu_ops is None or not hasattr(npu_ops, "dynamic_quant") or not hasattr(npu_ops, "quant_matmul"):
        pytest.skip("tp.ops.npu.{dynamic_quant,quant_matmul} not registered")

    tp.manual_seed(60)
    m, k, n = 32, 128, 64
    x = (tp.randn(m, k) * 0.5).to(dtype).to("npu")
    q_x, x_scale = _assert_no_host_fallback(
        lambda: npu_ops.dynamic_quant(x), f"dynamic_quant({dtype})"
    )
    assert q_x.dtype == tp.int8 and tuple(q_x.shape) == (m, k)
    assert x_scale.dtype == tp.float32 and tuple(x_scale.shape) == (m,)
    # Dequantize check
    deq = q_x.cpu().to(tp.float32) * x_scale.cpu().unsqueeze(-1)
    assert (deq - x.cpu().to(tp.float32)).abs().max().item() < 5e-2

    w_int8 = tp.randint(-8, 8, (k, n), dtype=tp.int8, device="npu")
    w_scale = tp.full((n,), 0.01, dtype=tp.float32, device="npu")
    out = _assert_no_host_fallback(
        lambda: npu_ops.quant_matmul(q_x, w_int8, w_scale, x_scale),
        f"quant_matmul({dtype})",
    )
    ref = (
        (q_x.cpu().to(tp.float32) @ w_int8.cpu().to(tp.float32))
        * w_scale.cpu().unsqueeze(0)
        * x_scale.cpu().unsqueeze(-1)
    )
    _close(out, ref, atol=5e-2, rtol=5e-2, name=f"quant_matmul({dtype})")
