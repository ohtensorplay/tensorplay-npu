"""Tests for the next-gen compiler stack: ACLGraph + Stax/Triton-Ascend 3.6.

Replaces legacy ONNX+ATC assumptions with clean verification of:
- ``CompilationSettings`` & ``backend="npu"`` discovery (no legacy ATC/ONNX)
- ``tp.compile(fn, backend="npu")`` modes: ``default``, ``reduce-overhead``, ``eager-graph``
- Multi-shape graph cache & shape guards
- ``tp.compile(fn, backend="stax")`` with Triton-Ascend 3.6 on Ascend A3
- Dynamic shapes, low precision (fp16/bf16), and autograd backward graphs
"""

from __future__ import annotations

import os
import sys

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

from tensorplay_npu.compiler.settings import (  # noqa: E402
    MODES,
    CompilationSettings,
    list_mode_options,
)

# -- Pure-Python settings & registration tests (run without device) ----------

def test_compiler_backend_is_discoverable():
    backends = tp.compiler.list_backends(include_unavailable=True)
    assert "npu" in backends


def test_compilation_settings_modes_and_validation():
    for mode in MODES:
        s = CompilationSettings.from_kwargs({"mode": mode})
        assert s.mode == mode
        opts = list_mode_options(mode)
        assert isinstance(opts, dict)

    assert CompilationSettings.from_kwargs({"mode": "eager-graph"}).use_stax is False
    assert CompilationSettings.from_kwargs({"mode": "eager-graph"}).use_aclgraph is True
    assert CompilationSettings.from_kwargs({"mode": "max-autotune-no-aclgraph"}).use_aclgraph is False

    # Prefixed option aliases
    aliased = CompilationSettings.from_kwargs(
        {"options": {"stax.cudagraphs": False, "npu.max_graph_entries": 8}}
    )
    assert aliased.use_aclgraph is False
    assert aliased.max_graph_entries == 8

    # Reject unknown mode, unknown option, and duplicate option
    with pytest.raises((TypeError, ValueError)):
        CompilationSettings.from_kwargs({"mode": "nonexistent-mode-xyz"})
    with pytest.raises(TypeError):
        CompilationSettings.from_kwargs({"options": {"legacy_atc_flag": True}})
    with pytest.raises(TypeError):
        CompilationSettings.from_kwargs({"use_aclgraph": False, "options": {"use_aclgraph": True}})
    with pytest.raises(ValueError):
        CompilationSettings(max_graph_entries=0)
    with pytest.raises(ValueError):
        CompilationSettings(capture_error_mode="invalid")


# -- Device tests (skip cleanly without toolkit or NPU) ----------------------

def _require_npu():
    if not os.path.isfile(os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")):
        pytest.skip("CANN toolkit not installed")
    tensorplay_npu.load()
    if not tp.npu.is_available():
        pytest.skip("no NPU device")


def _close(actual, expected, tol=1e-4, msg="mismatch"):
    assert actual.device.type == "npu", actual.device
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (msg, tuple(got.shape), tuple(want.shape))
    err = (got - want).abs().max().item()
    scale = max(want.abs().max().item(), 1.0)
    assert err <= tol * scale, f"{msg}: max error {err} (scale {scale}, tol {tol})"


@pytest.mark.parametrize("mode", ["default", "reduce-overhead", "eager-graph"])
def test_compile_npu_modes_match_eager(mode):
    _require_npu()

    def fn(x, w, b):
        return tp.softmax(tp.relu(x @ w + b), dim=-1)

    compiled = tp.compile(fn, backend="npu", mode=mode)
    for seed in (1, 2, 3):
        tp.manual_seed(seed)
        x = tp.randn(16, 64, device="npu")
        w = tp.randn(64, 32, device="npu") * 0.2
        b = tp.randn(32, device="npu") * 0.1
        got = compiled(x, w, b)
        want = fn(x, w, b)
        tp.npu.synchronize()
        _close(got, want, tol=1e-3, msg=f"mode={mode} seed={seed}")


def test_compile_npu_multi_shape_cache():
    _require_npu()

    def fn(x, y):
        return (x * 2.0 + y).relu().tanh()

    compiled = tp.compile(fn, backend="npu", mode="reduce-overhead")
    for shape in ((8, 32), (16, 64), (8, 32), (32, 16), (16, 64)):
        x = tp.randn(*shape, device="npu")
        y = tp.randn(*shape, device="npu")
        got = compiled(x, y)
        want = fn(x, y)
        tp.npu.synchronize()
        _close(got, want, tol=1e-4, msg=f"multi_shape={shape}")


@pytest.mark.parametrize("dtype,tol", [(tp.float16, 5e-3), (tp.bfloat16, 3e-2)])
def test_compile_npu_low_precision_and_training(dtype, tol):
    _require_npu()

    def step(x, w):
        return (x @ w).relu().sum()

    compiled = tp.compile(step, backend="npu")
    tp.manual_seed(12)
    x = (tp.randn(16, 64) * 0.25).to(dtype).to("npu")
    w = (tp.randn(64, 32) * 0.25).to(dtype).to("npu").requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    loss = compiled(x, w)
    loss.backward()
    ref_loss = step(x, w_ref)
    ref_loss.backward()
    tp.npu.synchronize()

    _close(loss, ref_loss, tol=tol, msg=f"compile train loss {dtype}")
    _close(w.grad, w_ref.grad, tol=tol * 2, msg=f"compile train grad {dtype}")


def test_compile_stax_triton_ascend_a3():
    _require_npu()
    from tensorplay_npu import _stax_npu

    if not _stax_npu.is_triton_npu_available():
        pytest.skip("Triton-Ascend not installed")

    def fn(x, y):
        return ((x * 1.5 + y).relu() + x.sigmoid()).softmax(dim=-1)

    compiled = tp.compile(fn, backend="stax", fullgraph=True, strict_native=True)
    for dtype, tol in ((tp.float32, 1e-4), (tp.float16, 1e-2), (tp.bfloat16, 4e-2)):
        x = tp.randn(16, 64, device="npu", dtype=dtype)
        y = tp.randn(16, 64, device="npu", dtype=dtype)
        got = compiled(x, y) if dtype == tp.float32 else tp.compile(
            fn, backend="stax", fullgraph=True, strict_native=True
        )(x, y)
        want = fn(x, y)
        tp.npu.synchronize()
        _close(got, want, tol=tol, msg=f"stax {dtype}")


def test_compile_stax_dynamic_shapes_and_backward():
    _require_npu()
    from tensorplay_npu import _stax_npu

    if not _stax_npu.is_triton_npu_available():
        pytest.skip("Triton-Ascend not installed")

    dyn = tp.compile(
        lambda x: (x * 2.0 - 0.5).relu().sigmoid(),
        backend="stax",
        fullgraph=True,
        strict_native=True,
        dynamic_shapes=True,
    )
    for shape in ((8, 32), (17, 64), (32, 128)):
        x = tp.randn(*shape, device="npu")
        got = dyn(x)
        want = (x * 2.0 - 0.5).relu().sigmoid()
        tp.npu.synchronize()
        _close(got, want, tol=1e-4, msg=f"stax dynamic {shape}")

    def train_fn(w, x):
        return (x @ w).relu().sum()

    compiled_train = tp.compile(train_fn, backend="stax", fullgraph=True, strict_native=True)
    x = tp.randn(16, 32, device="npu")
    w = tp.randn(32, 64, device="npu").requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    loss = compiled_train(w, x)
    loss.backward()
    ref_loss = train_fn(w_ref, x)
    ref_loss.backward()
    tp.npu.synchronize()
    _close(loss, ref_loss, tol=1e-4, msg="stax bwd loss")
    _close(w.grad, w_ref.grad, tol=1e-4, msg="stax bwd grad")


def test_no_torch_imported_during_compile():
    _require_npu()
    if "torch" in sys.modules:
        pytest.skip("torch already loaded in process")
    x = tp.randn(8, 32, device="npu")
    f = tp.compile(lambda a: (a + 1.0).relu(), backend="npu")
    _ = f(x)
    tp.npu.synchronize()
    assert "torch" not in sys.modules
