"""Tests for the like-random creation operators: rand_like and randn_like.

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


def rand(*shape, seed=0, dtype=tp.float32):
    tp.manual_seed(seed)
    return tp.randn(*shape).to(dtype)


def test_rand_like():
    x = rand(3000, 1000, seed=1).to("npu")
    r = tp.rand_like(x)
    assert r.shape == x.shape
    assert r.dtype == x.dtype
    assert r.device.type == "npu"
    host = r.cpu().to(tp.float32)
    assert float(host.min()) >= 0.0
    assert float(host.max()) <= 1.0
    assert abs(float(host.mean()) - 0.5) < 0.01


def test_rand_like_dtype():
    x = rand(2000, 2000, seed=2).to("npu")
    r = tp.rand_like(x, dtype=tp.float16)
    assert r.dtype == tp.float16
    assert r.device.type == "npu"


def test_randn_like():
    x = rand(3000, 1000, seed=3).to("npu")
    r = tp.randn_like(x)
    assert r.shape == x.shape
    assert r.dtype == x.dtype
    assert r.device.type == "npu"
    host = r.cpu().to(tp.float32)
    assert abs(float(host.mean())) < 0.01
    assert abs(float(host.std()) - 1.0) < 0.01


def test_randint_like():
    x = rand(500, 400, seed=4).to("npu")
    r = tp.randint_like(x, 0, 7, dtype=tp.float32)
    assert r.shape == x.shape
    assert r.dtype == tp.float32
    assert r.device.type == "npu"
    host = r.cpu().to(tp.float32)
    assert float(host.min()) >= 0.0
    assert float(host.max()) < 7.0
    assert abs(float(host.mean()) - 3.0) < 0.2
    # The codes are whole numbers, so a narrow interval repeats one value.
    constant = tp.randint_like(x, 2, 3, dtype=tp.int32)
    assert constant.device.type == "npu"
    assert set(constant.cpu().reshape([-1]).tolist()) == {2}