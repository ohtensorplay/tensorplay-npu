"""Tests for pseudo-quantization on the device.

The value path runs the affine shift-and-round operator; the backward pass
multiplies the gradient by the cached mask.  Each case compares the NPU result
with the host result for the same inputs.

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


def close(actual, expected, tol=1e-5, name="value"):
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    assert err <= tol, f"{name}: max error {err} (tolerance {tol})"


def same_mask(actual, expected):
    a = actual.cpu().to(tp.int8)
    b = expected.cpu().to(tp.int8)
    assert tuple(a.shape) == tuple(b.shape)
    assert a.equal(b), "mask differs"


def rand(*shape, seed=0):
    tp.manual_seed(seed)
    return (tp.randn(*shape) * 10).to(tp.float32)


# -- per tensor -------------------------------------------------------------


def test_fake_quant_per_tensor_scalar():
    x = rand(4, 6, seed=1)
    got = tp.fake_quantize_per_tensor_affine(x.to("npu"), 0.1, 3, -128, 127)
    want = tp.fake_quantize_per_tensor_affine(x, 0.1, 3, -128, 127)
    close(got, want, 1e-6, "fake_quantize_per_tensor_affine")


def test_fake_quant_per_tensor_tensor_qparams():
    x = rand(4, 6, seed=2)
    scale = tp.tensor([0.1], dtype=tp.float32)
    zp = tp.tensor([3], dtype=tp.int32)
    got = tp.fake_quantize_per_tensor_affine(
        x.to("npu"), scale.to("npu"), zp.to("npu"), -128, 127)
    want = tp.fake_quantize_per_tensor_affine(x, scale, zp, -128, 127)
    close(got, want, 1e-6, "fake_quantize_per_tensor_affine.tensor_qparams")


def test_fake_quant_per_tensor_cachemask():
    x = rand(4, 6, seed=3)
    got, gmask = tp.fake_quantize_per_tensor_affine_cachemask(
        x.to("npu"), 0.1, 3, -128, 127)
    want, wmask = tp.fake_quantize_per_tensor_affine_cachemask(x, 0.1, 3, -128, 127)
    assert gmask.dtype == tp.bool, gmask.dtype
    close(got, want, 1e-6, "cachemask value")
    same_mask(gmask, wmask)


def test_fake_quant_per_tensor_cachemask_tensor_qparams():
    x = rand(4, 6, seed=4)
    scale = tp.tensor([0.1], dtype=tp.float32)
    zp = tp.tensor([3], dtype=tp.int32)
    enabled = tp.tensor([1], dtype=tp.int32)
    args = (scale, zp, enabled, -128, 127)
    got, gmask = tp._fake_quantize_per_tensor_affine_cachemask_tensor_qparams(
        x.to("npu"), *(a.to("npu") for a in args))
    want, wmask = tp._fake_quantize_per_tensor_affine_cachemask_tensor_qparams(x, *args)
    close(got, want, 1e-6, "cachemask tensor qparams value")
    same_mask(gmask, wmask)


# -- per channel ------------------------------------------------------------


def test_fake_quant_per_channel():
    x = rand(5, 4, seed=5)
    scale = tp.tensor([0.1, 0.2, 0.05, 0.3, 0.15], dtype=tp.float32)
    zp = tp.tensor([1, -2, 0, 5, -1], dtype=tp.int32)
    got = tp.fake_quantize_per_channel_affine(
        x.to("npu"), scale.to("npu"), zp.to("npu"), 0, -128, 127)
    want = tp.fake_quantize_per_channel_affine(x, scale, zp, 0, -128, 127)
    close(got, want, 1e-6, "fake_quantize_per_channel_affine")


def test_fake_quant_per_channel_cachemask():
    x = rand(5, 4, seed=6)
    scale = tp.tensor([0.1, 0.2, 0.05, 0.3, 0.15], dtype=tp.float32)
    zp = tp.tensor([1, -2, 0, 5, -1], dtype=tp.int32)
    got, gmask = tp.fake_quantize_per_channel_affine_cachemask(
        x.to("npu"), scale.to("npu"), zp.to("npu"), 0, -128, 127)
    want, wmask = tp.fake_quantize_per_channel_affine_cachemask(x, scale, zp, 0, -128, 127)
    close(got, want, 1e-6, "per channel cachemask value")
    same_mask(gmask, wmask)


# -- backward ---------------------------------------------------------------


def test_fake_quant_backward():
    grad = rand(4, 6, seed=7)
    _, mask = tp.fake_quantize_per_tensor_affine_cachemask(grad, 0.1, 3, -128, 127)
    got = tp.fake_quantize_per_tensor_affine_cachemask_backward(
        grad.to("npu"), mask.to("npu"))
    want = tp.fake_quantize_per_tensor_affine_cachemask_backward(grad, mask)
    close(got, want, 1e-6, "cachemask backward")


def test_fake_quant_backward_per_channel():
    grad = rand(5, 4, seed=8)
    scale = tp.tensor([0.1, 0.2, 0.05, 0.3, 0.15], dtype=tp.float32)
    zp = tp.tensor([1, -2, 0, 5, -1], dtype=tp.int32)
    _, mask = tp.fake_quantize_per_channel_affine_cachemask(grad, scale, zp, 0, -128, 127)
    got = tp.fake_quantize_per_channel_affine_cachemask_backward(
        grad.to("npu"), mask.to("npu"))
    want = tp.fake_quantize_per_channel_affine_cachemask_backward(grad, mask)
    close(got, want, 1e-6, "per channel cachemask backward")