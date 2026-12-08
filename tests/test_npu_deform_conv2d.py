"""Tests for the deformable convolution.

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


def out_size(h, kh, stride, padding, dilation):
    return (h + 2 * padding - dilation * (kh - 1) - 1) // stride + 1


def run_deform(x, w, b, offset, mask, stride, padding, dilation, groups, offset_groups):
    return tp._C.deform_conv2d(
        x, w, offset, mask, b, list(stride), list(padding), list(dilation),
        groups, offset_groups, False)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("stride", [[1, 1], [2, 2]])
def test_deform_conv2d_zero_offset(groups, stride):
    n, c, h, wd = 2, 4, 8, 8
    kh, kw = 3, 3
    oc = 6
    padding = [1, 1]
    dilation = [1, 1]
    oh = out_size(h, kh, stride[0], padding[0], dilation[0])
    ow = out_size(wd, kw, stride[1], padding[1], dilation[1])

    x = rand(n, c, h, wd, seed=1)
    w = rand(oc, c // groups, kh, kw, seed=2)
    b = rand(oc, seed=3)
    offset_groups = groups
    offset = tp.zeros((n, 2 * offset_groups * kh * kw, oh, ow), dtype=tp.float32)
    mask = tp.zeros((n, 1), dtype=tp.float32)

    got = run_deform(x.to("npu"), w.to("npu"), b.to("npu"), offset.to("npu"),
                     mask.to("npu"), stride, padding, dilation, groups, offset_groups)
    want = tp._C.conv2d(x, w, b, stride, padding, dilation, groups)
    close(got, want, 1e-4, f"deform_conv2d zero offset groups={groups} stride={stride}")


@pytest.mark.parametrize("groups", [1, 2])
def test_deform_conv2d_offset(groups):
    n, c, h, wd = 2, 4, 8, 8
    kh, kw = 3, 3
    oc = 4
    stride = [1, 1]
    padding = [1, 1]
    dilation = [1, 1]
    oh = out_size(h, kh, stride[0], padding[0], dilation[0])
    ow = out_size(wd, kw, stride[1], padding[1], dilation[1])

    x = rand(n, c, h, wd, seed=4)
    w = rand(oc, c // groups, kh, kw, seed=5)
    b = rand(oc, seed=6)
    offset_groups = groups
    offset = rand(n, 2 * offset_groups * kh * kw, oh, ow, seed=7) * 0.5
    mask = tp.zeros((n, 1), dtype=tp.float32)

    got = run_deform(x.to("npu"), w.to("npu"), b.to("npu"), offset.to("npu"),
                     mask.to("npu"), stride, padding, dilation, groups, offset_groups)
    want = run_deform(x, w, b, offset, mask, stride, padding, dilation, groups, offset_groups)
    close(got, want, 1e-4, f"deform_conv2d offset groups={groups}")


def test_deform_conv2d_no_bias():
    n, c, h, wd = 2, 4, 8, 8
    kh, kw = 3, 3
    oc = 4
    groups = 1
    stride = [1, 1]
    padding = [1, 1]
    dilation = [1, 1]
    oh = out_size(h, kh, stride[0], padding[0], dilation[0])
    ow = out_size(wd, kw, stride[1], padding[1], dilation[1])

    x = rand(n, c, h, wd, seed=8)
    w = rand(oc, c // groups, kh, kw, seed=9)
    offset = tp.zeros((n, 2 * kh * kw, oh, ow), dtype=tp.float32)
    mask = tp.zeros((n, 1), dtype=tp.float32)

    got = tp._C.deform_conv2d(
        x.to("npu"), w.to("npu"), offset.to("npu"), mask.to("npu"), None,
        stride, padding, dilation, groups, groups, False)
    want = tp._C.conv2d(x, w, None, stride, padding, dilation, groups)
    close(got, want, 1e-4, "deform_conv2d no bias")


@pytest.mark.parametrize("groups", [1, 2])
def test_deform_conv2d_backward(groups):
    n, c, h, wd = 2, 4, 6, 6
    kh, kw = 3, 3
    oc = 4
    stride = [1, 1]
    padding = [1, 1]
    dilation = [1, 1]
    oh = out_size(h, kh, stride[0], padding[0], dilation[0])
    ow = out_size(wd, kw, stride[1], padding[1], dilation[1])
    offset_groups = groups

    x = rand(n, c, h, wd, seed=10)
    w = rand(oc, c // groups, kh, kw, seed=11)
    b = rand(oc, seed=12)
    offset = rand(n, 2 * offset_groups * kh * kw, oh, ow, seed=13) * 0.5
    mask = tp.zeros((n, 1), dtype=tp.float32)
    grad_output = rand(n, oc, oh, ow, seed=14)
    output_mask = [1, 1, 1, 0, 1]

    got = tp._C.deform_conv2d_backward(
        grad_output.to("npu"), x.to("npu"), w.to("npu"), offset.to("npu"),
        mask.to("npu"), b.to("npu"), stride, padding, dilation,
        groups, offset_groups, False, output_mask)
    want = tp._C.deform_conv2d_backward(
        grad_output, x, w, offset, mask, b, stride, padding, dilation,
        groups, offset_groups, False, output_mask)
    for i in (0, 1, 2, 4):
        close(got[i], want[i], 1e-4, f"deform_conv2d_backward output {i} groups={groups}")