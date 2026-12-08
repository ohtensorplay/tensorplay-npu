"""Tests for the quantized operator family.

Each operator is answered on the device from a real-valued view of its integer
operands, so the comparison is made on the dequantized values of the result.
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
    return tp.quantize_per_channel(t.to(tp.float32), scales, zero_points, axis, tp.qint8)


def deq(t):
    assert t.dtype == tp.qint8, t.dtype
    return tp.dequantize(t.cpu()).to(tp.float64)


def close(got, want, tol, name="value"):
    assert got.dtype == tp.qint8, (name, got.dtype)
    g = deq(got)
    w = deq(want)
    assert tuple(g.shape) == tuple(w.shape), (name, tuple(g.shape), tuple(w.shape))
    err = (g - w).abs().max().item()
    assert err <= tol, f"{name}: max error {err} (tolerance {tol})"


def rand(*shape, seed=0):
    tp.manual_seed(seed)
    return tp.randn(*shape).to(tp.float32)


# -- elementwise binary -----------------------------------------------------


def test_quantized_binary():
    a = quantize(rand(3, 4, seed=1) + 1.0, 0.05, 4)
    b = quantize(rand(3, 4, seed=2) + 1.5, 0.07, -3)
    args = (a.to("npu"), b.to("npu"), 0.05, 4, 0.07, -3, 0.1, 5)
    for name in ("add", "sub", "mul", "div"):
        got = getattr(tp, "quantized_" + name)(*args)
        want = getattr(tp, "quantized_" + name)(a, b, 0.05, 4, 0.07, -3, 0.1, 5)
        close(got, want, 0.2, "quantized_" + name)


# -- elementwise unary ------------------------------------------------------


def test_quantized_clamp():
    a = quantize(rand(3, 4, seed=3) * 4.0, 0.1, 2)
    got = tp.quantized_clamp(a.to("npu"), 0.1, 2, 0.2, 1, -0.5, 1.5)
    want = tp.quantized_clamp(a, 0.1, 2, 0.2, 1, -0.5, 1.5)
    close(got, want, 0.2, "quantized_clamp")


def test_quantized_activation_preserving():
    a = quantize(rand(3, 4, seed=4) * 3.0, 0.05, 3)
    for name in ("relu", "relu6"):
        got = getattr(tp, "quantized_" + name)(a.to("npu"))
        want = getattr(tp, "quantized_" + name)(a)
        close(got, want, 0.05, "quantized_" + name)


def test_quantized_activation_requantizing():
    a = quantize(rand(3, 4, seed=5), 0.05, 3)
    cases = {
        "leaky_relu": (lambda t: tp.quantized_leaky_relu(t, 0.1, 0.1, 0), 0.1),
        "elu": (lambda t: tp.quantized_elu(t, 0.1, 0, 1.0, 0.05, 0.05), 0.1),
        "hardswish": (lambda t: tp.quantized_hardswish(t, 0.1, 0), 0.1),
        "hardsigmoid": (lambda t: tp.quantized_hardsigmoid(t, 0.1, 0), 0.1),
        "sigmoid": (lambda t: tp.quantized_sigmoid(t, 0.1, 0), 0.1),
        "tanh": (lambda t: tp.quantized_tanh(t, 0.1, 0), 0.1),
    }
    for name, (fn, tol) in cases.items():
        close(fn(a.to("npu")), fn(a), tol, "quantized_" + name)


# -- concatenation ----------------------------------------------------------


def test_quantized_cat():
    a = quantize(rand(2, 3, seed=6), 0.05, 3)
    b = quantize(rand(4, 3, seed=7), 0.05, 3)
    got = tp.quantized_cat([a.to("npu"), b.to("npu")], 0)
    want = tp.quantized_cat([a, b], 0)
    close(got, want, 0.05, "quantized_cat")

    got = tp.quantized_cat_relu([a.to("npu"), b.to("npu")], 1, 0.1, 0)
    want = tp.quantized_cat_relu([a, b], 1, 0.1, 0)
    close(got, want, 0.1, "quantized_cat_relu")


# -- pooling ----------------------------------------------------------------


def test_quantized_max_pool():
    p1 = quantize(rand(1, 2, 8, seed=8), 0.05, 3)
    got = tp.quantized_max_pool1d(p1.to("npu"), [2], [2], [0], [1], False)
    want = tp.quantized_max_pool1d(p1, [2], [2], [0], [1], False)
    close(got, want, 0.05, "quantized_max_pool1d")

    p2 = quantize(rand(1, 2, 8, 8, seed=9), 0.05, 3)
    got = tp.quantized_max_pool2d(p2.to("npu"), [2, 2], [2, 2], [0, 0], [1, 1], False)
    want = tp.quantized_max_pool2d(p2, [2, 2], [2, 2], [0, 0], [1, 1], False)
    close(got, want, 0.05, "quantized_max_pool2d")

    p3 = quantize(rand(1, 2, 4, 4, 4, seed=10), 0.05, 3)
    got = tp.quantized_max_pool3d(p3.to("npu"), [2, 2, 2], [2, 2, 2], [0, 0, 0], [1, 1, 1],
                                  False)
    want = tp.quantized_max_pool3d(p3, [2, 2, 2], [2, 2, 2], [0, 0, 0], [1, 1, 1], False)
    close(got, want, 0.05, "quantized_max_pool3d")


# -- convolution ------------------------------------------------------------


def test_quantized_conv():
    x2 = quantize(rand(1, 2, 8, 8, seed=11), 0.05, 3)
    w2 = quantize(rand(4, 2, 3, 3, seed=12), 0.05, 0)
    args = (0.05, 3, 0.05, 0, 0.1, 0, [1, 1], [1, 1], [1, 1], 1)
    got = tp.quantized_conv2d(x2.to("npu"), w2.to("npu"), None, *args)
    want = tp.quantized_conv2d(x2, w2, None, *args)
    close(got, want, 0.2, "quantized_conv2d")

    x1 = quantize(rand(1, 2, 8, seed=13), 0.05, 3)
    w1 = quantize(rand(4, 2, 3, seed=14), 0.05, 0)
    args = (0.05, 3, 0.05, 0, 0.1, 0, [1], [0], [1], 1)
    got = tp.quantized_conv1d(x1.to("npu"), w1.to("npu"), None, *args)
    want = tp.quantized_conv1d(x1, w1, None, *args)
    close(got, want, 0.2, "quantized_conv1d")

    x3 = quantize(rand(1, 2, 6, 6, 6, seed=15), 0.05, 3)
    w3 = quantize(rand(4, 2, 3, 3, 3, seed=16), 0.05, 0)
    args = (0.05, 3, 0.05, 0, 0.1, 0, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)
    got = tp.quantized_conv3d(x3.to("npu"), w3.to("npu"), None, *args)
    want = tp.quantized_conv3d(x3, w3, None, *args)
    close(got, want, 0.2, "quantized_conv3d")


def test_quantized_conv2d_pack_roundtrip():
    w = quantize(rand(8, 4, 3, 3, seed=17), 0.05, 0)
    scales = tp.tensor([0.05] * 8)
    zero_points = tp.zeros((8,), dtype=tp.int64)
    packed, bias = tp.quantized_conv2d_prepack(w.to("npu"), scales.to("npu"),
                                               zero_points.to("npu"), None, False)
    assert packed.dtype == tp.float32
    restored, restored_bias = tp.quantized_conv2d_unpack(packed, bias, [8, 4, 3, 3], False, False)
    assert tuple(restored.shape) == (8, 4, 3, 3)
    assert tuple(restored_bias.shape) == (8,)
    want = tp.dequantize(w.cpu()).to(tp.float64)
    err = (restored.cpu().to(tp.float64) - want).abs().max().item()
    assert err <= 1e-5, f"packed weight error {err}"


# -- linear -----------------------------------------------------------------


def test_quantized_linear():
    x = quantize(rand(4, 3, seed=18), 0.05, 3)
    w = quantize(rand(5, 3, seed=19), 0.05, 0)
    scales = tp.tensor([0.05] * 5)
    zero_points = tp.zeros((5,), dtype=tp.int64)
    got = tp.quantized_linear(x.to("npu"), w.to("npu"), 0.05, 3, scales.to("npu"),
                              zero_points.to("npu"), None, 0.1, 0)
    want = tp.quantized_linear(x, w, 0.05, 3, scales, zero_points, None, 0.1, 0)
    close(got, want, 0.2, "quantized_linear")


def test_quantized_linear_per_channel():
    x = quantize(rand(4, 3, seed=20), 0.05, 3)
    w = quantize(rand(5, 3, seed=21), 0.05, 0)
    scales = tp.tensor([0.05, 0.06, 0.07, 0.08, 0.09])
    zero_points = tp.zeros((5,), dtype=tp.int64)
    got = tp.quantized_linear(x.to("npu"), w.to("npu"), 0.05, 3, scales.to("npu"),
                              zero_points.to("npu"), None, 0.1, 0)
    want = tp.quantized_linear(x, w, 0.05, 3, scales, zero_points, None, 0.1, 0)
    close(got, want, 0.2, "quantized_linear per-channel")


def test_quantized_linear_dynamic():
    x = rand(4, 3, seed=22)
    w = quantize(rand(5, 3, seed=23), 0.05, 0)
    scales = tp.tensor([0.05] * 5)
    zero_points = tp.zeros((5,), dtype=tp.int64)
    got = tp.quantized_linear_dynamic(x.to("npu"), w.to("npu"), scales.to("npu"),
                                      zero_points.to("npu"), None, False)
    want = tp.quantized_linear_dynamic(x, w, scales, zero_points, None, False)
    assert got.dtype == tp.float32
    err = (got.cpu().to(tp.float64) - want.cpu().to(tp.float64)).abs().max().item()
    assert err <= 0.2, f"quantized_linear_dynamic: max error {err}"


# -- normalization ----------------------------------------------------------


def test_quantized_norms():
    x = quantize(rand(2, 4, 5, seed=24), 0.05, 3)
    mean = tp.zeros((4,), dtype=tp.float32)
    var = tp.ones((4,), dtype=tp.float32)
    weight = tp.ones((4,), dtype=tp.float32)
    bias = tp.zeros((4,), dtype=tp.float32)
    for name in ("batch_norm", "batch_norm_relu"):
        got = getattr(tp, "quantized_" + name)(x.to("npu"), weight.to("npu"), bias.to("npu"),
                                               mean.to("npu"), var.to("npu"), 1e-5, 0.1, 0)
        want = getattr(tp, "quantized_" + name)(x, weight, bias, mean, var, 1e-5, 0.1, 0)
        close(got, want, 0.2, "quantized_" + name)

    got = tp.quantized_layer_norm(x.to("npu"), [5], None, None, 1e-5, 0.1, 0)
    want = tp.quantized_layer_norm(x, [5], None, None, 1e-5, 0.1, 0)
    close(got, want, 0.2, "quantized_layer_norm")

    got = tp.quantized_group_norm(x.to("npu"), 2, None, None, 1e-5, 0.1, 0)
    want = tp.quantized_group_norm(x, 2, None, None, 1e-5, 0.1, 0)
    close(got, want, 0.2, "quantized_group_norm")

    got = tp.quantized_instance_norm(x.to("npu"), None, None, 1e-5, 0.1, 0)
    want = tp.quantized_instance_norm(x, None, None, 1e-5, 0.1, 0)
    close(got, want, 0.2, "quantized_instance_norm")