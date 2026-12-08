"""Tests for the reduction adjoints: the mean and sum gradient helpers.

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


@pytest.mark.parametrize("dims", [[1], [-1], [0, 2], [-2, -1]])
@pytest.mark.parametrize("keepdim", [False, True])
def test_mean_dim_backward(dims, keepdim):
    x = rand(2, 3, 4, seed=1)
    grad = x.mean(dim=dims, keepdim=keepdim)
    got = tp._C.mean_dim_backward(grad.to("npu"), x.to("npu"), dims, keepdim)
    close(got, tp._C.mean_dim_backward(grad, x, dims, keepdim), 1e-6, "mean_dim_backward")


@pytest.mark.parametrize("dims", [[1], [-1], [0, 2], [-2, -1]])
@pytest.mark.parametrize("keepdim", [False, True])
def test_sum_dim_backward(dims, keepdim):
    x = rand(2, 3, 4, seed=2)
    grad = x.sum(dim=dims, keepdim=keepdim)
    got = tp._C._sum_dim_backward(grad.to("npu"), x.to("npu"), dims, keepdim)
    close(got, tp._C._sum_dim_backward(grad, x, dims, keepdim), 0.0, "sum_dim_backward")


def test_mean_autograd():
    x = rand(2, 3, 4, seed=3)
    host = x.clone().requires_grad_(True)
    host.mean(dim=[1, 2]).sum().backward()
    dev = x.to("npu").requires_grad_(True)
    dev.mean(dim=[1, 2]).sum().backward()
    close(dev.grad, host.grad, 1e-6, "mean autograd")


def test_sum_autograd():
    x = rand(2, 3, 4, seed=4)
    host = x.clone().requires_grad_(True)
    host.sum(dim=[0, 2], keepdim=True).sum().backward()
    dev = x.to("npu").requires_grad_(True)
    dev.sum(dim=[0, 2], keepdim=True).sum().backward()
    close(dev.grad, host.grad, 0.0, "sum autograd")