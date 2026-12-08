"""Tests for the elementwise ternary select: choose either of two scalars
according to a condition tensor with broadcasting.

Needs an NPU and the toolkit.
"""

import os

import numpy as np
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
    want = np.asarray(expected, dtype=np.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = float(np.abs(got.numpy() - want).max())
    scale = float(np.abs(want).max())
    assert err <= tol or (scale > 0 and err / scale <= tol), (
        f"{name}: max error {err} on scale {scale}")


def even_mask(*shape):
    return (tp.arange(int(np.prod(shape))) % 2 == 0).reshape(*shape)


@pytest.mark.parametrize("shape", [(4,), (3, 4), (2, 3, 4)])
@pytest.mark.parametrize("s1,s2", [(1.0, 2.0), (-0.5, 3.5), (0.0, 1.0)])
def test_where_scalar_float(shape, s1, s2):
    cond = even_mask(*shape)
    want = np.where(np.arange(int(np.prod(shape))).reshape(shape) % 2 == 0, s1, s2)
    got = tp._C.where(cond.to("npu"), s1, s2)
    close(got, want, 1e-5, "where.Scalar")


@pytest.mark.parametrize("shape", [(5,), (2, 3)])
def test_where_scalar_int(shape):
    cond = even_mask(*shape)
    want = np.where(np.arange(int(np.prod(shape))).reshape(shape) % 2 == 0, 7, -1)
    got = tp._C.where(cond.to("npu"), 7, -1)
    close(got, want.astype(np.int64), 1e-5, "where.Scalar.int")