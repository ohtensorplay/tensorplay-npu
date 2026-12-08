"""Tests for the least common multiple of two tensors.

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
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    assert err <= tol, f"{name}: max error {err}"


def test_lcm():
    a = tp.tensor([12, 18, 24], dtype=tp.int32)
    b = tp.tensor([8, 12, 36], dtype=tp.int32)
    close(tp._C.lcm(a.to("npu"), b.to("npu")), tp._C.lcm(a, b), name="lcm")


def test_lcm_zero_and_negative():
    # A pair of zeros folds to zero; the answer is the absolute value.
    a = tp.tensor([0, 0, -4, 6], dtype=tp.int32)
    b = tp.tensor([0, 3, 6, -9], dtype=tp.int32)
    close(tp._C.lcm(a.to("npu"), b.to("npu")), tp._C.lcm(a, b), name="lcm zero/negative")


@pytest.mark.parametrize("dtype", [tp.int16, tp.int32])
def test_lcm_broadcast(dtype):
    a = tp.from_numpy(
        np.random.default_rng(0).integers(1, 1000, (7, 9)).astype(
            np.int16 if dtype == tp.int16 else np.int32)).to(dtype)
    b = tp.from_numpy(
        np.random.default_rng(1).integers(1, 100, (1, 9)).astype(
            np.int16 if dtype == tp.int16 else np.int32)).to(dtype)
    close(tp._C.lcm(a.to("npu"), b.to("npu")), tp._C.lcm(a, b), name=f"lcm broadcast {dtype}")


def test_lcm_():
    a = tp.tensor([12, 18, 24], dtype=tp.int32)
    b = tp.tensor([8, 12, 36], dtype=tp.int32)
    got = a.to("npu")
    tp._C.lcm_(got, b.to("npu"))
    close(got, tp._C.lcm(a, b), name="lcm_")