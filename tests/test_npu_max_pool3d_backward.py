"""Tests for the max-pooling gradient that recomputes the window winners.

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
    ((1, 2, 4, 4, 4), [2, 2, 2], [2, 2, 2], [0, 0, 0], [1, 1, 1], False),
    ((2, 3, 5, 7, 7), [3, 2, 2], [], [1, 1, 1], [1, 1, 1], True),
]


@pytest.mark.parametrize("shape,ks,st,pad,dil,ceil", CASES)
def test_max_pool3d_backward(shape, ks, st, pad, dil, ceil):
    x = rand(*shape, seed=1)
    out = tp._C.max_pool3d(x, ks, st, pad, dil, ceil)
    g = rand(*out.shape, seed=2)
    args = (ks, st, pad, dil, ceil)
    got = tp._C.max_pool3d_backward(g.to("npu"), x.to("npu"), *args)
    want = tp._C.max_pool3d_backward(g, x, *args)
    close(got, want, 1e-4, f"max_pool3d_backward {shape}")