"""Tests for the any-rank replication and reflection padding.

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


CASES = [
    ((12,), (2, 3)),
    ((5, 12), (2, 2, 1, 1)),
    ((2, 4, 8, 10), (1, 1, 1, 1, 1, 1)),
]


@pytest.mark.parametrize("shape,pad", CASES)
def test_replication_pad_nd(shape, pad):
    x = rand(*shape, seed=1)
    got = tp._C.replication_pad_nd(x.to("npu"), list(pad))
    want = tp._C.replication_pad_nd(x, list(pad))
    close(got, want, 1e-4, f"replication_pad_nd {shape} {pad}")


@pytest.mark.parametrize("shape,pad", CASES)
def test_replication_pad_nd_backward(shape, pad):
    x = rand(*shape, seed=2)
    g = tp._C.replication_pad_nd(x, list(pad))
    got = tp._C.replication_pad_nd_backward(g.to("npu"), x.to("npu"), list(pad))
    want = tp._C.replication_pad_nd_backward(g, x, list(pad))
    close(got, want, 1e-4, f"replication_pad_nd_backward {shape} {pad}")


@pytest.mark.parametrize("shape,pad", CASES)
def test_reflection_pad_nd(shape, pad):
    x = rand(*shape, seed=3)
    got = tp._C.reflection_pad_nd(x.to("npu"), list(pad))
    want = tp._C.reflection_pad_nd(x, list(pad))
    close(got, want, 1e-4, f"reflection_pad_nd {shape} {pad}")


@pytest.mark.parametrize("shape,pad", CASES)
def test_reflection_pad_nd_backward(shape, pad):
    x = rand(*shape, seed=4)
    g = tp._C.reflection_pad_nd(x, list(pad))
    got = tp._C.reflection_pad_nd_backward(g.to("npu"), x.to("npu"), list(pad))
    want = tp._C.reflection_pad_nd_backward(g, x, list(pad))
    close(got, want, 1e-4, f"reflection_pad_nd_backward {shape} {pad}")