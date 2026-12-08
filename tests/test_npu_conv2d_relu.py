"""Tests for the fused convolution and rectifier.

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


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("groups", [1, 2])
def test_conv2d_relu(bias, groups):
    x = rand(2, 4, 8, 8, seed=1)
    w = rand(4, 4 // groups, 3, 3, seed=2)
    b = rand(4, seed=3) if bias else None
    args = (([1, 1]), ([1, 1]), ([1, 1]), groups)
    got = tp._C.conv2d_relu(
        x.to("npu"), w.to("npu"), b.to("npu") if bias else None, *args)
    want = tp._C.conv2d_relu(x, w, b, *args)
    close(got, want, 1e-4, f"conv2d_relu bias={bias} groups={groups}")


def test_conv2d_relu_stride_padding():
    x = rand(1, 2, 9, 9, seed=4)
    w = rand(3, 2, 3, 3, seed=5)
    b = rand(3, seed=6)
    args = (([2, 2]), ([1, 1]), ([1, 1]), 1)
    got = tp._C.conv2d_relu(x.to("npu"), w.to("npu"), b.to("npu"), *args)
    want = tp._C.conv2d_relu(x, w, b, *args)
    close(got, want, 1e-4, "conv2d_relu stride/padding")