"""Tests for the loss-scale update.

Each branch is exercised on the same state: an overflow backs the scale off,
the tracker counts non-overflow steps, and reaching the interval grows the
scale.  Needs an NPU and the toolkit.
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


def run(device, scale, tracker, found_inf, growth=2.0, backoff=0.5, interval=3):
    s = tp.tensor([scale], dtype=tp.float32).to(device)
    t = tp.tensor([tracker], dtype=tp.int32).to(device)
    f = tp.tensor([found_inf], dtype=tp.float32).to(device)
    out = tp._amp_update_scale_(s, t, f, growth, backoff, interval)
    return out.cpu(), s.cpu(), t.cpu()


@pytest.mark.parametrize("found_inf", [0.0, 1.0])
@pytest.mark.parametrize("tracker", [0, 1, 2, 3])
def test_amp_update_scale(found_inf, tracker):
    got_out, got_scale, got_tracker = run("npu", 8.0, tracker, found_inf)
    want_out, want_scale, want_tracker = run("cpu", 8.0, tracker, found_inf)
    assert tuple(got_scale.shape) == tuple(want_scale.shape)
    assert got_scale.item() == want_scale.item(), (got_scale.item(), want_scale.item())
    assert got_tracker.item() == want_tracker.item(), (
        got_tracker.item(), want_tracker.item())
    assert got_out.item() == want_out.item()