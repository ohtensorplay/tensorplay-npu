"""Tests for elementwise tensor equality.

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


def test_equal_float():
    tp.manual_seed(1)
    a = tp.randn(4, 5).to(tp.float32)
    assert tp.equal(a.to("npu"), a.to("npu")) is True
    b = a + 1.0
    assert tp.equal(a.to("npu"), b.to("npu")) is False


def test_equal_integer():
    a = tp.tensor([[1, 2], [3, 4]])
    assert tp.equal(a.to("npu"), a.to("npu")) is True
    b = tp.tensor([[1, 2], [3, 5]])
    assert tp.equal(a.to("npu"), b.to("npu")) is False


def test_equal_nan():
    a = tp.tensor([float("nan")])
    assert tp.equal(a.to("npu"), a.to("npu")) is False


def test_equal_shape_mismatch():
    a = tp.randn(2, 3).to(tp.float32)
    b = tp.randn(3, 2).to(tp.float32)
    assert tp.equal(a.to("npu"), b.to("npu")) is False