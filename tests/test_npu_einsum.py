"""Tests for the contraction engine (einsum) as a device composition.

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


def check(equation, *shapes):
    ops = [rand(*shape, seed=i + 1) for i, shape in enumerate(shapes)]
    got = tp.einsum(equation, *[op.to("npu") for op in ops])
    want = tp.einsum(equation, *ops)
    close(got, want, 1e-4, f"einsum {equation}")


def test_einsum_matmul():
    check("ij,jk->ik", (3, 4), (4, 5))


def test_einsum_outer():
    check("i,j->ij", (5,), (6,))


def test_einsum_transpose():
    check("ij->ji", (4, 7))


def test_einsum_sum():
    check("ij->i", (4, 7))


def test_einsum_reduce_all():
    check("ij->", (4, 7))


def test_einsum_batched_matmul():
    check("bij,bjk->bik", (2, 3, 4), (2, 4, 5))


def test_einsum_inner():
    check("i,i->", (8,), (8,))


def test_einsum_chain():
    check("ij,jk,kl->il", (2, 3), (3, 4), (4, 5))