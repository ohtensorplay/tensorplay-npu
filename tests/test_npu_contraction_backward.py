"""Tests for the contraction backward helpers: the matmul/inner gradient
functions, the permutation adjoint, the scalar-base foreach power, the
cloner and the dropout double backward.  Needs an NPU and the toolkit.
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


# -- matmul backward ----------------------------------------------------------

@pytest.mark.parametrize("self_shape,other_shape", [
    ((3,), (3,)),
    ((3,), (3, 4)),
    ((2, 3), (3, 4)),
    ((5, 2, 3), (3, 4)),
    ((2, 1, 3), (3, 4)),
    ((1, 3), (6, 3, 4)),
    ((2, 1, 3, 5), (4, 5, 2)),
])
def test_matmul_backward(self_shape, other_shape):
    self = rand(*self_shape, seed=1)
    other = rand(*other_shape, seed=2)
    grad = tp.matmul(self, other)
    if grad.dim() == 0:
        grad = grad.reshape([1, 1])
    got_self = tp.matmul_backward_self(grad.to("npu"), self.to("npu"), other.to("npu"))
    got_other = tp.matmul_backward_other(grad.to("npu"), self.to("npu"), other.to("npu"))
    close(got_self, tp.matmul_backward_self(grad, self, other), name="matmul_backward_self")
    close(got_other, tp.matmul_backward_other(grad, self, other), name="matmul_backward_other")


def test_matmul_backward_autograd():
    a = rand(1, 3, 4, seed=3).requires_grad_(True)
    b = rand(5, 4, 2, seed=4).requires_grad_(True)
    a.to("npu").matmul(b.to("npu")).sum().backward()
    assert tuple(a.grad.shape) == (1, 3, 4)
    assert tuple(b.grad.shape) == (5, 4, 2)


# -- inner backward -----------------------------------------------------------

@pytest.mark.parametrize("self_shape,other_shape", [
    ((4,), (4,)),
    ((3, 4), (4,)),
    ((5, 3, 4), (2, 4)),
    ((), (2, 3)),
    ((2, 3), ()),
])
def test_inner_backward(self_shape, other_shape):
    self = tp.tensor(1.5) if not self_shape else rand(*self_shape, seed=5)
    other = tp.tensor(-0.75) if not other_shape else rand(*other_shape, seed=6)
    grad = tp.inner(self, other)
    got_self = tp.inner_backward_self(grad.to("npu"), self.to("npu"), other.to("npu"))
    got_other = tp.inner_backward_other(grad.to("npu"), self.to("npu"), other.to("npu"))
    close(got_self, tp.inner_backward_self(grad, self, other), name="inner_backward_self")
    close(got_other, tp.inner_backward_other(grad, self, other), name="inner_backward_other")


# -- permutation adjoint ------------------------------------------------------

@pytest.mark.parametrize("dims", [
    [2, 0, 1],
    [1, 0],
    [0, 2, 3, 1],
])
def test_permute_backward(dims):
    x = rand(*[2, 3, 4, 5][:len(dims)], seed=7)
    grad = rand(*[x.shape[d] for d in dims], seed=8)
    got = tp.permute_backward(grad.to("npu"), x.to("npu"), dims)
    close(got, tp.permute_backward(grad, x, dims), 0.0, "permute_backward")


# -- foreach ------------------------------------------------------------------

def test_foreach_pow_scalar_tensor():
    lists = [rand(3, 4, seed=9), rand(5, seed=10), rand(2, 3, 4, seed=11)]
    got = tp._foreach_pow(2.0, [t.to("npu") for t in lists])
    want = tp._foreach_pow(2.0, lists)
    for i, (a, b) in enumerate(zip(got, want)):
        close(a, b, 1e-5, f"_foreach_pow.ScalarAndTensor[{i}]")


def test_foreach_clone():
    lists = [rand(3, 4, seed=12), rand(5, seed=13)]
    got = tp._foreach_clone([t.to("npu") for t in lists])
    want = tp._foreach_clone(lists)
    for i, (a, b) in enumerate(zip(got, want)):
        close(a, b, 1e-6, f"_foreach_clone[{i}]")


# -- dropout double backward --------------------------------------------------

@pytest.mark.parametrize("dtype,tol", [(tp.float32, 1e-5), (tp.float16, 1e-2)])
def test_native_dropout_double_backward(dtype, tol):
    gg = rand(6, 7, seed=14, dtype=dtype)
    grad = rand(6, 7, seed=15, dtype=dtype)
    mask = (rand(6, 7, seed=16) > 0.0)
    got = tp.native_dropout_double_backward(
        gg.to("npu"), grad.to("npu"), mask.to("npu"), 2.0)
    want = tp.native_dropout_double_backward(gg, grad, mask, 2.0)
    close(got, want, tol, "native_dropout_double_backward")