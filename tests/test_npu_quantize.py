"""Tests for affine quantization.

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


def close_dequant(actual, expected, tol=1e-5, name="value"):
    assert actual.device.type == "npu", actual.device
    got = tp.dequantize(actual.cpu()).to(tp.float64)
    want = tp.dequantize(expected.cpu()).to(tp.float64)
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


@pytest.mark.parametrize("dtype", [tp.qint8, tp.quint8, tp.qint32])
def test_quantize_per_tensor(dtype):
    x = rand(4, 6, seed=1)
    got = tp.quantize_per_tensor(x.to("npu"), 0.2, 5, dtype)
    want = tp.quantize_per_tensor(x, 0.2, 5, dtype)
    close_dequant(got, want, 1e-6, f"quantize_per_tensor {dtype}")


@pytest.mark.parametrize("dtype", [tp.qint8, tp.quint8, tp.qint32])
def test_quantize_per_channel(dtype):
    x = rand(2, 6, 4, seed=2)
    scales = tp.ones((6,)).to(tp.float32) * 0.1
    zero_points = tp.zeros((6,), dtype=tp.int32)
    got = tp.quantize_per_channel(
        x.to("npu"), scales.to("npu"), zero_points.to("npu"), 1, dtype)
    want = tp.quantize_per_channel(x, scales, zero_points, 1, dtype)
    close_dequant(got, want, 1e-6, f"quantize_per_channel {dtype}")