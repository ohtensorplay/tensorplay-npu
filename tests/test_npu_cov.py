"""Tests for the covariance and its correlation-coefficient rescaling.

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


@pytest.mark.parametrize("shape", [(8,), (8, 3), (16, 4), (4, 1)])
@pytest.mark.parametrize("correction", [0, 1])
def test_cov(shape, correction):
    x = rand(*shape, seed=1)
    got = tp._C.cov(x.to("npu"), correction)
    want = tp._C.cov(x, correction)
    close(got, want, 1e-4, f"cov {shape} correction={correction}")


@pytest.mark.parametrize("shape", [(8,), (8, 3), (16, 4)])
def test_corrcoef(shape):
    x = rand(*shape, seed=2)
    got = tp._C.corrcoef(x.to("npu"))
    want = tp._C.corrcoef(x)
    close(got, want, 1e-4, f"corrcoef {shape}")