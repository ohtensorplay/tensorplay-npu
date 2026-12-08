"""Tests for the depthwise three-dimensional convolution.

The reference is the grouped volume convolution with one group per input
channel.  Needs an NPU and the toolkit.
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


def grouped(x, w, b, stride, padding, dilation):
    return tp._C.conv3d(x, w, b, stride, padding, dilation, x.size(-4))


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 4e-3)])
@pytest.mark.parametrize("bias", [False, True])
def test_conv_depthwise3d(dtype, tol, bias):
    x = rand(2, 3, 5, 6, 7, seed=1, dtype=dtype)
    w = rand(3, 1, 3, 2, 2, seed=2, dtype=dtype)
    b = rand(3, seed=3, dtype=dtype) if bias else None
    args = (([1, 1, 1]), ([0, 0, 0]), ([1, 1, 1]))
    got = tp._C.conv_depthwise3d(
        x.to("npu"), w.to("npu"), [3, 2, 2], b.to("npu") if bias else None, *args)
    want = grouped(x, w, b, *args)
    close(got, want, tol, f"conv_depthwise3d bias={bias}")


def test_conv_depthwise3d_stride_padding_dilation():
    x = rand(1, 2, 7, 8, 9, seed=4)
    w = rand(2, 1, 2, 3, 2, seed=5)
    b = rand(2, seed=6)
    args = (([2, 1, 2]), ([1, 2, 0]), ([1, 2, 1]))
    got = tp._C.conv_depthwise3d(x.to("npu"), w.to("npu"), [2, 3, 2], b.to("npu"), *args)
    want = grouped(x, w, b, *args)
    close(got, want, 1e-4, "conv_depthwise3d stride/padding/dilation")