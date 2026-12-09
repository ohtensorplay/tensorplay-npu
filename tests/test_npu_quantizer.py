"""Tests for the quantizer metadata and quantized allocation entries.

The metadata entries only inspect the quantizer a tensor carries, and the
conversion entries place a raw code tensor on the real line.  Each case builds
the same tensor on the host and on the device and compares the observable
results.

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


def quantize(t, scale, zero_point):
    return tp.quantize_per_tensor(t.to(tp.float32), scale, zero_point, tp.qint8)


def quantize_channel(t, scales, zero_points, axis=0):
    return tp.quantize_per_channel(
        t.to(tp.float32), scales, zero_points, axis, tp.qint8)


def close(actual, expected, tol, name="value"):
    g = actual.to(tp.float64)
    w = expected.to(tp.float64)
    assert tuple(g.shape) == tuple(w.shape), (name, tuple(g.shape), tuple(w.shape))
    if g.numel() == 0:
        return
    err = (g - w).abs().max().item()
    assert err <= tol, f"{name}: max error {err} (tolerance {tol})"


def rand(*shape, seed=0):
    tp.manual_seed(seed)
    return tp.randn(*shape)


# -- per-tensor metadata ----------------------------------------------------


def test_metadata_per_tensor():
    x = rand(4, 6, seed=1)
    host = quantize(x, 0.1, 3)
    dev = host.to("npu")
    assert tp.q_scale(dev) == tp.q_scale(host)
    assert tp.q_zero_point(dev) == tp.q_zero_point(host)
    assert tp.qscheme(dev) == tp.qscheme(host)
    assert tp.int_repr(dev).cpu().equal(tp.int_repr(host))
    close(tp.dequantize(dev).cpu(), tp.dequantize(host), 1e-6, "dequantize.self")


# -- per-channel metadata ---------------------------------------------------


def test_metadata_per_channel():
    x = rand(5, 4, seed=2)
    scales = tp.tensor([0.1, 0.2, 0.05, 0.3, 0.15], dtype=tp.float32)
    zero_points = tp.tensor([1, -2, 0, 5, -1], dtype=tp.int32)
    host = quantize_channel(x, scales, zero_points, 0)
    dev = host.to("npu")
    assert tp.qscheme(dev) == tp.qscheme(host)
    assert tp.q_per_channel_axis(dev) == tp.q_per_channel_axis(host)
    close(tp.q_per_channel_scales(dev).to(tp.float64), scales.to(tp.float64), 1e-6,
          "q_per_channel_scales")
    assert tp.q_per_channel_zero_points(dev).to(tp.int64).equal(
        tp.q_per_channel_zero_points(host).to(tp.int64))
    close(tp.dequantize(dev).cpu(), tp.dequantize(host), 1e-6, "dequantize per channel")


# -- allocation -------------------------------------------------------------


def test_empty_affine_quantized():
    q = tp._empty_affine_quantized(
        (3, 4), dtype=tp.qint8, device="npu", scale=0.1, zero_point=2)
    assert q.device.type == "npu", q.device
    assert q.dtype == tp.qint8, q.dtype
    assert tuple(q.shape) == (3, 4)
    assert tp.q_scale(q) == pytest.approx(0.1)
    assert tp.q_zero_point(q) == 2
    q.fill_(5)
    close(tp.dequantize(q).cpu(), tp.full((3, 4), (5 - 2) * 0.1), 1e-6, "empty fill")


def test_empty_per_channel_affine_quantized():
    scales = tp.tensor([0.1, 0.2, 0.05, 0.3], dtype=tp.float32)
    zero_points = tp.tensor([1, -2, 0, 5], dtype=tp.int32)
    q = tp._empty_per_channel_affine_quantized(
        (4, 3), scales=scales, zero_points=zero_points, axis=0,
        dtype=tp.qint8, device="npu")
    assert q.device.type == "npu", q.device
    assert q.dtype == tp.qint8, q.dtype
    assert tp.q_per_channel_axis(q) == 0
    close(tp.q_per_channel_scales(q).to(tp.float64), scales.to(tp.float64), 1e-6,
          "empty per channel scales")


# -- code attachment --------------------------------------------------------


def test_make_per_tensor_quantized_tensor():
    codes = tp.tensor([[1, -2, 3], [4, 0, -5], [-6, 7, 8]], dtype=tp.int8)
    dev = tp._make_per_tensor_quantized_tensor(codes.to("npu"), 0.1, 3)
    host = tp._make_per_tensor_quantized_tensor(codes, 0.1, 3)
    assert dev.device.type == "npu", dev.device
    assert dev.dtype == tp.qint8, dev.dtype
    assert tp.q_scale(dev) == pytest.approx(tp.q_scale(host))
    assert tp.q_zero_point(dev) == tp.q_zero_point(host)
    assert tp.int_repr(dev).cpu().equal(codes)
    close(tp.dequantize(dev).cpu(), tp.dequantize(host), 1e-6, "make per tensor")


def test_make_per_channel_quantized_tensor():
    codes = tp.tensor([[1, -2, 3], [4, 0, -5], [-6, 7, 8]], dtype=tp.int8)
    scales = tp.tensor([0.1, 0.2, 0.3], dtype=tp.float32)
    zero_points = tp.tensor([1, -2, 0], dtype=tp.int32)
    dev = tp._make_per_channel_quantized_tensor(codes.to("npu"), scales, zero_points, 0)
    host = tp._make_per_channel_quantized_tensor(codes, scales, zero_points, 0)
    assert dev.device.type == "npu", dev.device
    assert dev.dtype == tp.qint8, dev.dtype
    assert tp.q_per_channel_axis(dev) == 0
    close(tp.q_per_channel_scales(dev).to(tp.float64), scales.to(tp.float64), 1e-6,
          "make per channel scales")
    assert tp.int_repr(dev).cpu().equal(codes)
    close(tp.dequantize(dev).cpu(), tp.dequantize(host), 1e-6, "make per channel")


def test_empty_quantized():
    src = quantize(tp.randn(2, 3), 0.1, 3)
    dev = tp.empty_quantized((2, 3), src.to("npu"), device="npu")
    assert dev.device.type == "npu", dev.device
    assert dev.dtype == tp.qint8, dev.dtype
    assert tuple(dev.shape) == (2, 3)
    assert tp.q_scale(dev) == pytest.approx(tp.q_scale(src))
    assert tp.q_zero_point(dev) == tp.q_zero_point(src)


def test_quantize_per_tensor_dynamic():
    x = randn(4, 6, seed=9)
    for dtype in (tp.qint8, tp.quint8):
        for reduce_range in (False, True):
            got = tp.quantize_per_tensor_dynamic(x.to("npu"), dtype, reduce_range)
            want = tp.quantize_per_tensor_dynamic(x, dtype, reduce_range)
            assert got.dtype == want.dtype, got.dtype
            name = f"dynamic {dtype} reduce={reduce_range}"
            assert tp.q_scale(got) == pytest.approx(tp.q_scale(want)), name
            assert tp.q_zero_point(got) == tp.q_zero_point(want), name
            close(tp.dequantize(got).cpu(), tp.dequantize(want), 1e-6, name)


def test_choose_qparams_per_tensor():
    x = rand(64, 32, seed=10) * 7
    for reduce_range in (False, True):
        got = tp._C._choose_qparams_per_tensor(x.to("npu"), reduce_range)
        want = tp._C._choose_qparams_per_tensor(x, reduce_range)
        name = f"choose qparams reduce={reduce_range}"
        assert got[0] == want[0], (name, got[0], want[0])
        assert got[1] == want[1], (name, got[1], want[1])


def test_choose_qparams_per_tensor_degenerate():
    # A window with zero width takes the unit-ish step, and offset windows are
    # widened so the origin stays on the grid.
    cases = [tp.zeros((8, 8), dtype=tp.float32),
             tp.full((8, 8), 3.0, dtype=tp.float32),
             tp.full((8, 8), -2.0, dtype=tp.float32)]
    for host in cases:
        got = tp._C._choose_qparams_per_tensor(host.to("npu"), False)
        want = tp._C._choose_qparams_per_tensor(host, False)
        assert got[0] == want[0], (got, want)
        assert got[1] == want[1], (got, want)
