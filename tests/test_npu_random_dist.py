"""Tests for the distribution draws and the position of the random stream.

The distribution entries map a uniform draw through an inverse distribution
function, so their checks read sample statistics rather than exact values.  The
stream entries check that successive launches advance the position and that a
reseed returns to the same start.

Needs an NPU and the toolkit.
"""

import math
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


def draw(size, seed):
    """A device buffer of zeros, seeded before the distribution draw."""
    tp.manual_seed(seed)
    return tp.zeros(size, dtype=tp.float32).to("npu")


def samples(t):
    return np.sort(t.cpu().numpy().reshape(-1))


# -- cauchy_ ---------------------------------------------------------------


def test_cauchy_location_and_spread():
    x = draw(1_000_000, 21)
    tp.cauchy_(x, 2.0, 0.5)
    a = samples(x)
    n = a.size
    median = float(np.median(a))
    q25, q75 = float(a[n // 4]), float(a[3 * n // 4])
    assert abs(median - 2.0) < 0.02, median
    # The quartiles sit one scale either side of the location.
    assert abs((q75 - q25) - 1.0) < 0.05, (q25, q75)


def test_cauchy_narrow_stays_finite():
    x = draw(100_000, 22).to(tp.float16)
    tp.cauchy_(x, 0.0, 1.0)
    assert np.isfinite(x.cpu().numpy()).all()


# -- geometric_ ------------------------------------------------------------


def test_geometric_support_and_mean():
    x = draw(1_000_000, 31)
    tp.geometric_(x, 0.3)
    a = samples(x)
    assert float(a.min()) >= 1.0
    assert np.array_equal(a, np.ceil(a)), "the trial counts are whole numbers"
    assert abs(float(a.mean()) - 1.0 / 0.3) < 0.02, float(a.mean())


# -- log_normal_ -----------------------------------------------------------


def test_log_normal_median():
    x = draw(1_000_000, 41)
    tp.log_normal_(x, 0.1, 0.2)
    a = samples(x)
    assert float(a.min()) > 0.0
    assert abs(float(np.median(a)) - math.exp(0.1)) < 0.01, float(np.median(a))


# -- stream position -------------------------------------------------------


def test_draws_advance_and_reseed():
    x = tp.zeros(4096, dtype=tp.float32).to("npu")
    tp.manual_seed(7)
    first = tp.rand_like(x).cpu()
    second = tp.rand_like(x).cpu()
    assert not first.equal(second), "successive draws share the stream position"
    tp.manual_seed(7)
    assert tp.rand_like(x).cpu().equal(first)


def test_dropout_mask_advances():
    tp.manual_seed(9)
    x = tp.zeros(256, 256, dtype=tp.float32).to("npu")
    _, first = tp._C.native_dropout(x, 0.5, True)
    _, second = tp._C.native_dropout(x, 0.5, True)
    assert not first.cpu().equal(second.cpu()), "the mask repeats across launches"
