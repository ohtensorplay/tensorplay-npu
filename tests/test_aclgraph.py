"""Tests for native ACLGraph capture and replay (``tp.npu.NPUGraph`` & ``tp.accelerator.Graph``).

Needs an Ascend NPU with CANN 9.2+ ACLGraph support; skipped cleanly when the
toolkit or device is absent.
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

if not hasattr(tp.npu, "NPUGraph"):
    pytest.skip("tp.npu.NPUGraph not available in this build", allow_module_level=True)


def _assert_close(actual, expected, tol=1e-4, msg="mismatch"):
    assert actual.device.type == "npu", actual.device
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (msg, tuple(got.shape), tuple(want.shape))
    err = (got - want).abs().max().item()
    scale = max(want.abs().max().item(), 1.0)
    assert err <= tol * scale, f"{msg}: max error {err} (scale {scale}, tol {tol})"


def test_is_current_stream_capturing_state():
    assert tp.npu.is_current_stream_capturing() is False
    g = tp.npu.NPUGraph()
    stream = tp.npu.Stream()
    x = tp.randn(32, 64, device="npu")
    # Warmup so caching allocator and op cache are populated before capture.
    with tp.npu.stream(stream):
        _ = (x + 1.0).relu()
    stream.synchronize()

    with tp.npu.stream(stream):
        assert tp.npu.is_current_stream_capturing() is False
        g.capture_begin()
        try:
            assert tp.npu.is_current_stream_capturing() is True
            _ = (x + 1.0).relu()
        finally:
            g.capture_end()
        assert tp.npu.is_current_stream_capturing() is False
    g.reset()


def test_npu_graph_capture_and_replay_multiple_inputs():
    tp.manual_seed(0)
    static_x = tp.randn(32, 64, device="npu")
    w = tp.randn(64, 48, device="npu")
    b = tp.randn(48, device="npu")

    # Warmup on side stream before capture
    s = tp.npu.Stream()
    with tp.npu.stream(s):
        _ = (static_x @ w + b).relu()
    s.synchronize()

    g = tp.npu.NPUGraph()
    with tp.npu.graph(g, stream=s):
        static_y = (static_x @ w + b).relu()

    for seed in (1, 2, 3):
        tp.manual_seed(seed)
        new_x = tp.randn(32, 64, device="npu")
        static_x.copy_(new_x)
        g.replay()
        tp.npu.synchronize()
        expected = (new_x @ w + b).relu()
        _assert_close(static_y, expected, tol=1e-4, msg=f"replay seed={seed}")

    g.reset()


@pytest.mark.parametrize("dtype,tol", [(tp.float16, 5e-3), (tp.bfloat16, 2e-2)])
def test_npu_graph_low_precision_mlp_chain(dtype, tol):
    tp.manual_seed(7)
    static_x = tp.randn(16, 128, dtype=dtype, device="npu")
    w1 = tp.randn(128, 256, dtype=dtype, device="npu") * 0.05
    w2 = tp.randn(256, 128, dtype=dtype, device="npu") * 0.05

    s = tp.npu.Stream()
    with tp.npu.stream(s):
        _ = ((static_x @ w1).relu() @ w2) + static_x
    s.synchronize()

    g = tp.npu.NPUGraph()
    with tp.npu.graph(g, stream=s):
        static_out = ((static_x @ w1).relu() @ w2) + static_x

    tp.manual_seed(11)
    x2 = tp.randn(16, 128, dtype=dtype, device="npu")
    static_x.copy_(x2)
    g.replay()
    tp.npu.synchronize()

    expected = ((x2 @ w1).relu() @ w2) + x2
    _assert_close(static_out, expected, tol=tol, msg=f"low_prec {dtype}")
    g.reset()


def test_accelerator_graph_interop():
    assert tp.accelerator.current_accelerator().type == "npu"
    tp.manual_seed(42)
    static_x = tp.randn(16, 32, device="npu")
    w = tp.randn(32, 32, device="npu")

    s = tp.npu.Stream()
    with tp.npu.stream(s):
        _ = (static_x @ w).tanh()
    s.synchronize()

    g = tp.accelerator.Graph()
    with tp.npu.stream(s):
        g.capture_begin()
        static_y = (static_x @ w).tanh()
        g.capture_end()

    x2 = tp.randn(16, 32, device="npu")
    static_x.copy_(x2)
    g.replay()
    tp.npu.synchronize()
    _assert_close(static_y, (x2 @ w).tanh(), tol=1e-4, msg="accelerator.Graph")
    g.reset()


def test_mempool_sharing_and_stable_memory():
    pool = tp.npu.graph_pool_handle() if hasattr(tp.npu, "graph_pool_handle") else None
    if pool is None and hasattr(tp.npu, "MemPool"):
        pool = tp.npu.MemPool().id

    tp.manual_seed(100)
    x1 = tp.randn(64, 64, device="npu")
    w1 = tp.randn(64, 64, device="npu") * 0.1
    x2 = tp.randn(64, 64, device="npu")
    w2 = tp.randn(64, 64, device="npu") * 0.1

    s = tp.npu.Stream()
    with tp.npu.stream(s):
        _ = (x1 @ w1).relu()
        _ = (x2 @ w2).sigmoid()
    s.synchronize()

    g1 = tp.npu.NPUGraph()
    g2 = tp.npu.NPUGraph()
    with tp.npu.graph(g1, pool=pool, stream=s):
        y1 = (x1 @ w1).relu()

    shared_pool = g1.pool() if callable(getattr(g1, "pool", None)) else pool
    with tp.npu.graph(g2, pool=shared_pool, stream=s):
        y2 = (x2 @ w2).sigmoid()

    tp.npu.synchronize()
    reserved_before = tp.npu.memory_reserved()

    for i in range(10):
        tp.manual_seed(200 + i)
        nx1 = tp.randn(64, 64, device="npu")
        nx2 = tp.randn(64, 64, device="npu")
        x1.copy_(nx1)
        x2.copy_(nx2)
        g1.replay()
        g2.replay()
        tp.npu.synchronize()
        _assert_close(y1, (nx1 @ w1).relu(), tol=1e-4, msg=f"pool g1 iter={i}")
        _assert_close(y2, (nx2 @ w2).sigmoid(), tol=1e-4, msg=f"pool g2 iter={i}")

    assert tp.npu.memory_reserved() <= reserved_before + (4 << 20)
    g1.reset()
    g2.reset()


def test_multi_shape_interleaved_graphs():
    shapes = [(16, 64), (48, 64), (32, 128)]
    graphs = []
    s = tp.npu.Stream()

    for idx, (m, k) in enumerate(shapes):
        tp.manual_seed(300 + idx)
        sx = tp.randn(m, k, device="npu")
        sw = tp.randn(k, k, device="npu") * 0.1
        with tp.npu.stream(s):
            _ = (sx @ sw).relu()
        s.synchronize()
        g = tp.npu.NPUGraph()
        with tp.npu.graph(g, stream=s):
            sy = (sx @ sw).relu()
        graphs.append((g, sx, sw, sy))

    for step in range(3):
        for idx, (g, sx, sw, sy) in enumerate(graphs):
            tp.manual_seed(400 + step * 10 + idx)
            nx = tp.randn(*sx.shape, device="npu")
            sx.copy_(nx)
            g.replay()
            tp.npu.synchronize()
            _assert_close(sy, (nx @ sw).relu(), tol=1e-4, msg=f"shape={sx.shape}")

    for g, *_ in graphs:
        g.reset()


def test_graph_training_step_capture_and_replay():
    tp.manual_seed(55)
    w = tp.randn(64, 64, device="npu") * 0.1
    w.requires_grad_(True)
    static_x = tp.randn(16, 64, device="npu")
    static_t = tp.randn(16, 64, device="npu")

    # Warmup one forward + backward step
    s = tp.npu.Stream()
    with tp.npu.stream(s):
        loss = ((static_x @ w).relu() - static_t).pow(2).mean()
        loss.backward()
        w.grad = None
    s.synchronize()

    g = tp.npu.NPUGraph()
    with tp.npu.graph(g, stream=s):
        static_loss = ((static_x @ w).relu() - static_t).pow(2).mean()
        static_loss.backward()

    tp.manual_seed(77)
    nx = tp.randn(16, 64, device="npu")
    nt = tp.randn(16, 64, device="npu")
    static_x.copy_(nx)
    static_t.copy_(nt)
    if w.grad is not None:
        w.grad.zero_()
    g.replay()
    tp.npu.synchronize()

    # Compare against fresh eager backward
    w_ref = w.detach().clone().requires_grad_(True)
    ref_loss = ((nx @ w_ref).relu() - nt).pow(2).mean()
    ref_loss.backward()
    tp.npu.synchronize()
    _assert_close(static_loss, ref_loss, tol=1e-4, msg="graph bwd loss")
    _assert_close(w.grad, w_ref.grad, tol=1e-4, msg="graph bwd grad")
    g.reset()


def test_graph_error_handling():
    g = tp.npu.NPUGraph()
    # Replaying an empty/uncaptured graph must raise RuntimeError
    with pytest.raises(RuntimeError):
        g.replay()
    # Ending capture when no capture is active must raise RuntimeError
    with pytest.raises(RuntimeError):
        g.capture_end()
    # Reset on an uncaptured graph should be safe
    g.reset()
