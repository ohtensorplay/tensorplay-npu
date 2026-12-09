"""Tests for the feature-map dropout and the alpha dropout family.

The mask keeps one entry per sample and channel and broadcasts over the
spatial axes, so the returned mask is directly comparable with the output.
The alpha dropout pulls the kept lanes towards a negative saturation value and
returns the same kind of mask; both backward passes are a mask multiply with
the layer's own scale.
Needs an NPU and the toolkit.
"""

import math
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


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 1e-2)])
def test_native_feature_dropout(dtype, tol):
    tp.manual_seed(7)
    x = tp.randn(8, 16, 4, 4).to(dtype)
    p = 0.35
    out, mask = tp._C.native_feature_dropout(x.to("npu"), p)
    assert tuple(out.shape) == tuple(x.shape)
    assert tuple(mask.shape) == (8, 16, 1, 1)
    assert mask.dtype == tp.float32
    values = set(mask.cpu().reshape([-1]).tolist())
    assert values <= {0.0, 1.0}, values
    close(out, x.to("npu") * mask.to(dtype) / (1.0 - p), tol, "native_feature_dropout")
    kept = mask.cpu().sum().item() / mask.numel()
    assert abs(kept - (1.0 - p)) <= 0.2, kept


def test_native_feature_dropout_keeps_everything():
    tp.manual_seed(8)
    x = tp.randn(4, 6, 3, 2)
    out, mask = tp._C.native_feature_dropout(x.to("npu"), 0.0)
    assert float(mask.cpu().min()) == 1.0
    close(out, x.to("npu"), 1e-6, "native_feature_dropout p=0")


def test_native_feature_dropout_backward():
    tp.manual_seed(11)
    x = tp.randn(4, 8, 3, 3).to(tp.float32).to("npu")
    grad = (tp.randn(4, 8, 3, 3) * 2).to(tp.float32).to("npu")
    p = 0.3
    _, mask = tp._C.native_feature_dropout(x, p)
    got = tp._C._feature_dropout_backward(grad, mask, p)
    assert got.device.type == "npu"
    close(got, grad * mask.to(tp.float32) / (1.0 - p), 1e-6, "feature_dropout_backward")
    # A boolean mask answers the same gradient.
    bool_mask = mask.to(tp.bool).to("npu")
    got_bool = tp._C._feature_dropout_backward(grad, bool_mask, p)
    assert got_bool.device.type == "npu"
    close(got_bool, grad * bool_mask.to(tp.float32) / (1.0 - p), 1e-6,
          "feature_dropout_backward bool")


ALPHA = 1.7580993408473766


def alpha_scale(p):
    return 1.0 / math.sqrt((ALPHA * ALPHA * p + 1.0) * (1.0 - p))


@pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 0.9])
def test_native_alpha_dropout(p):
    tp.manual_seed(9)
    x = (tp.randn(16, 32).to(tp.float32) * 3).to("npu")
    out, mask = tp._C.native_alpha_dropout(x, p)
    assert out.device.type == "npu" and mask.device.type == "npu"
    assert mask.dtype == tp.float32
    values = set(mask.cpu().reshape([-1]).tolist())
    assert values <= {0.0, 1.0}, values
    a = alpha_scale(p)
    expected = mask.to(tp.float32) * (x * a + ALPHA * a) + ALPHA * a * (p - 1.0)
    close(out, expected, 1e-6, "native_alpha_dropout")
    kept = mask.cpu().sum().item() / mask.numel()
    assert abs(kept - (1.0 - p)) <= 0.2, kept


def test_alpha_dropout_backward():
    tp.manual_seed(10)
    x = (tp.randn(8, 16) * 2).to(tp.float32).to("npu")
    grad = tp.randn(8, 16).to(tp.float32).to("npu")
    p = 0.4
    _, mask = tp._C.native_alpha_dropout(x, p)
    got = tp._C._alpha_dropout_backward(grad, mask, p)
    assert got.device.type == "npu"
    close(got, grad * mask.to(tp.float32) * alpha_scale(p), 1e-6,
          "_alpha_dropout_backward")