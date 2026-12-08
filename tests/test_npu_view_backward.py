"""Tests for the view adjoints: squeeze, select and slice backward.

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


def close(actual, expected, tol=1e-6, name="value"):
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


@pytest.mark.parametrize("shape", [(2, 1, 3), (1, 1), (4, 1, 1, 2)])
def test_squeeze_backward(shape):
    x = rand(*shape, seed=1)
    squeezed = x.squeeze()
    grad = rand(*squeezed.shape, seed=2)
    got = tp.squeeze_backward(grad.to("npu"), x.to("npu"))
    close(got, tp.squeeze_backward(grad, x), 0.0, "squeeze_backward")


@pytest.mark.parametrize("dim,index", [(0, 1), (1, 2), (-1, 0)])
def test_select_backward(dim, index):
    x = rand(3, 4, seed=3)
    grad = x.select(dim, index)
    got = tp.select_backward(grad.to("npu"), x.to("npu"), dim, index)
    close(got, tp.select_backward(grad, x, dim, index), 0.0, "select_backward")


@pytest.mark.parametrize("dim,start,end,step", [
    (1, 1, 3, 1),
    (0, 0, None, 2),
    (-1, 1, None, 1),
])
def test_slice_backward(dim, start, end, step):
    x = rand(4, 5, seed=4)
    grad = x.slice(dim, start, end, step)
    got = tp.slice_backward(grad.to("npu"), x.to("npu"), dim, start, end, step)
    close(got, tp.slice_backward(grad, x, dim, start, end, step), 0.0, "slice_backward")


def test_select_autograd():
    x = rand(2, 3, 4, seed=5)
    host = x.clone().requires_grad_(True)
    host.select(1, 1).sum().backward()
    dev = x.to("npu").requires_grad_(True)
    dev.select(1, 1).sum().backward()
    close(dev.grad, host.grad, 0.0, "select autograd")


def test_slice_autograd():
    x = rand(3, 8, seed=6)
    host = x.clone().requires_grad_(True)
    host.slice(1, 2, 6, 2).sum().backward()
    dev = x.to("npu").requires_grad_(True)
    dev.slice(1, 2, 6, 2).sum().backward()
    close(dev.grad, host.grad, 0.0, "slice autograd")