"""Tests for the linear-algebra reduction family: the power sum over the named
dimensions, keeping them as size one when requested.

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


@pytest.mark.parametrize("shape", [(2, 3, 4), (4,), (2, 3), (2, 3, 4, 5)])
@pytest.mark.parametrize("ord", [1.0, 2.0, 3.0])
def test_linalg_powsum_all(shape, ord):
    x = rand(*shape, seed=1)
    got = tp._C.linalg__powsum(x.to("npu"), ord)
    want = tp._C.linalg__powsum(x, ord)
    close(got, want, 1e-5, "linalg__powsum")


@pytest.mark.parametrize("shape,dims", [
    ((2, 3, 4), [1]),
    ((2, 3, 4), [0, 2]),
    ((2, 3, 4, 5), [1, 2]),
])
@pytest.mark.parametrize("ord", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("keepdim", [True, False])
def test_linalg_powsum_dims(shape, dims, ord, keepdim):
    x = rand(*shape, seed=2)
    got = tp._C.linalg__powsum(x.to("npu"), ord, dim=dims, keepdim=keepdim)
    want = tp._C.linalg__powsum(x, ord, dim=dims, keepdim=keepdim)
    close(got, want, 1e-5, "linalg__powsum")

def test_linalg_slogdet():
    a = rand(3, 4, 4, seed=3)
    a = a.matmul(a.transpose(-2, -1)).add(tp.eye(4))
    got_sign, got_log = tp._C.linalg_slogdet(a.to("npu"))
    want_sign, want_log = tp._C.linalg_slogdet(a)
    close(got_sign, want_sign, 1e-4, "linalg_slogdet sign")
    close(got_log, want_log, 1e-4, "linalg_slogdet log")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 1e-2)])
def test_linalg_tensorinv(dtype, tol):
    x = rand(2, 3, 2, 3, seed=4, dtype=dtype)
    got = tp._C.linalg_tensorinv(x.to("npu"), 2)
    want = tp._C.linalg_tensorinv(x, 2)
    close(got, want, tol, "linalg_tensorinv")


@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-4), (tp.float16, 1e-2)])
@pytest.mark.parametrize("dims", [None, [3, 1]])
def test_linalg_tensorsolve(dims, dtype, tol):
    a = rand(2, 2, 2, 2, seed=5, dtype=dtype)
    b = rand(2, 2, seed=6, dtype=dtype)
    got = tp._C.linalg_tensorsolve(a.to("npu"), b.to("npu"), dims)
    want = tp._C.linalg_tensorsolve(a, b, dims)
    close(got, want, tol, f"linalg_tensorsolve dims={dims}")


@pytest.mark.parametrize("shape", [(2, 5, 4), (3, 4, 4)])
def test_linalg_polar(shape):
    a = rand(*shape, seed=7)
    got_u, got_h = tp._C.linalg_polar(a.to("npu"))
    want_u, want_h = tp._C.linalg_polar(a)
    close(got_u, want_u, 1e-4, "linalg_polar U")
    close(got_h, want_h, 1e-4, "linalg_polar H")


@pytest.mark.parametrize("offset", [0, 1, -1])
@pytest.mark.parametrize("dim1,dim2", [(-2, -1), (0, 2), (2, 0)])
def test_linalg_diagonal(offset, dim1, dim2):
    x = rand(3, 4, 5, seed=8)
    got = tp.linalg_diagonal(x.to("npu"), offset=offset, dim1=dim1, dim2=dim2)
    want = tp.linalg_diagonal(x, offset=offset, dim1=dim1, dim2=dim2)
    assert got.device.type == "npu", got.device
    assert tuple(got.shape) == tuple(want.shape), (tuple(got.shape), tuple(want.shape))
    assert got.cpu().equal(want)


def test_linalg_diagonal_errors():
    x = tp.zeros(3, 4)
    with pytest.raises(RuntimeError):
        tp.linalg_diagonal(x.to("npu"), dim1=1, dim2=1)
    with pytest.raises(RuntimeError):
        tp.linalg_diagonal(tp.zeros(4).to("npu"))
