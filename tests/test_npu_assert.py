"""Tests for the assertion entries: a true predicate passes, a false one raises
and the message the caller supplied is the one reported.  The chained form
returns an untouched copy of the token it hangs the check behind.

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


def test_assert_async_passes_on_nonzero():
    tp._C._assert_async(tp.ones(1).to("npu"))
    tp._C._assert_async(tp.full((1,), -2.0).to("npu"))


def test_assert_async_raises_on_zero():
    with pytest.raises(RuntimeError):
        tp._C._assert_async(tp.zeros(1).to("npu"))


def test_assert_async_reports_the_supplied_message():
    with pytest.raises(RuntimeError, match="the predicate did not hold"):
        tp._C._assert_async(tp.zeros(1).to("npu"), "the predicate did not hold")


def test_assert_async_rejects_an_ambiguous_shape():
    with pytest.raises(RuntimeError):
        tp._C._assert_async(tp.zeros(2).to("npu"))


def test_functional_assert_async_returns_the_token():
    token = tp.arange(6.0).reshape(2, 3).to("npu")
    out = tp._C._functional_assert_async(tp.ones(1).to("npu"), "fine", token)
    assert out.device.type == "npu"
    assert tuple(out.shape) == (2, 3)
    assert out.cpu().equal(token.cpu())
    with pytest.raises(RuntimeError, match="chained check"):
        tp._C._functional_assert_async(tp.zeros(1).to("npu"), "chained check", token)
