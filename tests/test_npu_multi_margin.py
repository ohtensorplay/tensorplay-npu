"""Tests for the multiclass hinge loss and its input gradient.

Needs an NPU and the toolkit.
"""

import os

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)
tensorplay_npu.load()
if not tp.npu.is_available():
    pytest.skip("no NPU device", allow_module_level=True)


def close(actual, expected, tol=1e-4, name="value"):
    assert actual.device.type == "npu", actual.device
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    assert err <= tol or (scale > 0 and err / scale <= tol), (
        f"{name}: max error {err} on scale {scale} (tolerance {tol})")


def rand(*shape, seed=0, dtype=tp.float32):
    tp.manual_seed(seed)
    return tp.randn(*shape).to(dtype)


def make(n, c, seed):
    tp.manual_seed(seed)
    x = rand(n, c, seed=seed)
    tp.manual_seed(seed + 100)
    t = tp.randint(0, c, (n,))
    w = tp.rand(c)
    return x, t, w


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_multi_margin_loss(p, reduction, weighted):
    x, t, w = make(4, 6, 1)
    wn = w.to("npu") if weighted else None
    wc = w if weighted else None
    got = tp._C.multi_margin_loss(x.to("npu"), t.to("npu"), p, 1.0, wn, reduction)
    want = tp._C.multi_margin_loss(x, t, p, 1.0, wc, reduction)
    close(got, want, 1e-4, f"multi_margin_loss p={p} red={reduction} w={weighted}")


def test_multi_margin_loss_unbatched():
    tp.manual_seed(5)
    x = rand(5, seed=5)
    t = tp.tensor([2], dtype=tp.int64).reshape(())
    for p in (1, 2):
        for reduction in (0, 1):
            got = tp._C.multi_margin_loss(x.to("npu"), t.to("npu"), p, 1.0, None, reduction)
            want = tp._C.multi_margin_loss(x, t, p, 1.0, None, reduction)
            close(got, want, 1e-4, f"unbatched p={p} red={reduction}")


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("weighted", [False, True])
def test_multi_margin_loss_backward(p, reduction, weighted):
    x, t, w = make(3, 6, 16)
    wn = w.to("npu") if weighted else None
    wc = w if weighted else None
    # The seed follows the forward's result shape.
    if reduction == 0:
        g = rand(3, seed=17)
    else:
        tp.manual_seed(17)
        g = tp.randn()
    got = tp._C.multi_margin_loss_backward(
        g.to("npu"), x.to("npu"), t.to("npu"), p, 0.8, wn, reduction)
    want = tp._C.multi_margin_loss_backward(g, x, t, p, 0.8, wc, reduction)
    close(got, want, 1e-4, f"multi_margin_loss_backward p={p} red={reduction} w={weighted}")