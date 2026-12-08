"""Tests for block-wise affine quantization.

The device path is compared with the host path on the same grid; the
quantized direction is checked both as raw codes and through the matching
dequantization.  Needs an NPU and the toolkit.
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
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    assert err <= tol or (scale > 0 and err / scale <= tol), (
        f"{name}: max error {err} on scale {scale} (tolerance {tol})")


def blocks(shape, block_size):
    n = 1
    for size, block in zip(shape, block_size):
        b = min(size, block)
        n *= (size + b - 1) // b
    return n


CASES = [
    ((4, 6), [2, 3]),
    ((5, 7), [3, 2]),
    ((3, 4, 5), [1, 2, 5]),
    ((2, 3, 4, 5), [2, 1, 3, 2]),
]


@pytest.mark.parametrize("shape,block_size", CASES)
@pytest.mark.parametrize("dtype,qmin,qmax", [
    (tp.qint8, -128, 127),
    (tp.quint8, 0, 255),
    (tp.qint8, -100, 90),
])
def test_quantize_affine(shape, block_size, dtype, qmin, qmax):
    tp.manual_seed(hash((shape, tuple(block_size), qmin)) & 0xFFFF)
    x = (tp.randn(*shape) * 2).to(tp.float32)
    n = blocks(shape, block_size)
    scales = tp.rand(n) * 0.4 + 0.05
    zero_points = (tp.randn(n) * 10).to(tp.int32)
    got = tp.quantize_affine(
        x.to("npu"), block_size, scales.to("npu"), zero_points.to("npu"),
        dtype, qmin, qmax)
    want = tp.quantize_affine(x, block_size, scales, zero_points, dtype, qmin, qmax)
    assert got.dtype == dtype, (got.dtype, dtype)
    close(got.to(tp.int32), want.to(tp.int32), 0.5, f"quantize_affine codes {dtype}")


@pytest.mark.parametrize("shape,block_size", CASES)
def test_dequantize_affine(shape, block_size):
    tp.manual_seed(sum(shape) + sum(block_size))
    q = tp.quantize_affine(
        (tp.randn(*shape) * 2).to(tp.float32), block_size,
        tp.rand(blocks(shape, block_size)) * 0.4 + 0.05,
        None, tp.qint8, -128, 127)
    n = blocks(shape, block_size)
    scales = tp.rand(n) * 0.4 + 0.05
    zero_points = (tp.randn(n) * 10).to(tp.int32)
    got = tp.dequantize_affine(
        q.to("npu"), block_size, scales.to("npu"), zero_points.to("npu"))
    want = tp.dequantize_affine(q, block_size, scales, zero_points)
    assert got.dtype == tp.float32
    close(got, want, 1e-6, "dequantize_affine")


def test_affine_scalar_parameters():
    x = (tp.randn(5, 7) * 2).to(tp.float32)
    block_size = [3, 2]
    scale = tp.tensor(0.1)
    got = tp.quantize_affine(x.to("npu"), block_size, scale.to("npu"), None,
                             tp.qint8, -128, 127)
    want = tp.quantize_affine(x, block_size, scale, None, tp.qint8, -128, 127)
    close(got.to(tp.int32), want.to(tp.int32), 0.5, "scalar scale codes")
    got_d = tp.dequantize_affine(got.to("npu"), block_size, scale.to("npu"), None)
    want_d = tp.dequantize_affine(want, block_size, scale, None)
    close(got_d, want_d, 1e-6, "scalar scale dequant")


def test_affine_half_input():
    tp.manual_seed(19)
    x = (tp.randn(3, 5) * 2).to(tp.float16)
    block_size = [2, 3]
    n = blocks((3, 5), block_size)
    scales = tp.rand(n) * 0.2 + 0.05
    got = tp.quantize_affine(x.to("npu"), block_size, scales.to("npu"),
                             None, tp.qint8, -128, 127)
    want = tp.quantize_affine(x, block_size, scales, None, tp.qint8, -128, 127)
    close(got.to(tp.int32), want.to(tp.int32), 0.5, "half input codes")


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_affine_round_half_even(scale):
    # Exact half positions exercise the tie-to-even rule.
    values = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    x = (tp.tensor(values, dtype=tp.float32) * float(scale)).reshape(2, 3)
    got = tp.quantize_affine(x.to("npu"), [2, 3], tp.tensor(float(scale)).to("npu"),
                             None, tp.qint8, -128, 127)
    want = tp.quantize_affine(x, [2, 3], tp.tensor(float(scale)), None,
                              tp.qint8, -128, 127)
    close(got.to(tp.int32), want.to(tp.int32), 0.5, "tie codes")

@pytest.mark.parametrize("shape,block_size", CASES)
@pytest.mark.parametrize("float8_dtype", [tp.float8_e4m3fn, tp.float8_e5m2])
@pytest.mark.parametrize("bounds", [(None, None), (0.1, 2.0), (2.0, 0.1)])
def test_choose_scale_float8(shape, block_size, float8_dtype, bounds):
    tp.manual_seed(sum(shape) + sum(block_size))
    x = (tp.randn(*shape) * 3).to(tp.float32)
    lb, ub = bounds
    got = tp.choose_scale_float8(
        x.to("npu"), block_size, float8_dtype, lb, ub)
    want = tp.choose_scale_float8(x, block_size, float8_dtype, lb, ub)
    assert got.dtype == tp.float32
    close(got, want, 1e-6, "choose_scale_float8")


def test_choose_scale_float8_half_input():
    x = (tp.randn(8, 12) * 2).to(tp.float16)
    got = tp.choose_scale_float8(x.to("npu"), [2, 4], tp.float8_e4m3fn, 0.2, 1.5)
    want = tp.choose_scale_float8(x, [2, 4], tp.float8_e4m3fn, 0.2, 1.5)
    close(got, want, 1e-6, "choose_scale_float8 half")
