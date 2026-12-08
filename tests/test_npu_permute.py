"""Tests for the permutation view.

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


@pytest.mark.parametrize("dims", [[2, 0, 1], [1, 2, 0], [-1, 0, 1]])
def test_permute(dims):
    x = rand(2, 3, 4, seed=1)
    got = tp._C.permute(x.to("npu"), list(dims))
    want = tp._C.permute(x, list(dims))
    close(got, want, 1e-5, f"permute {dims}")


def test_permute_downstream():
    x = rand(2, 3, 4, seed=2)
    x_npu = x.to("npu")
    view = tp._C.permute(x_npu, [2, 0, 1])
    got = view.mul(view)
    want = tp._C.permute(x, [2, 0, 1])
    want = want.mul(want)
    close(got, want, 1e-5, "permute downstream")


def test_permute_identity():
    x = rand(3, 5, seed=3)
    got = tp._C.permute(x.to("npu"), [0, 1])
    want = tp._C.permute(x, [0, 1])
    close(got, want, 1e-5, "permute identity")