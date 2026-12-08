"""Tests for the aligned region pooling.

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


def rand(*shape, seed=0):
    tp.manual_seed(seed)
    return tp.randn(*shape).to(tp.float32)


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("sampling_ratio", [2, 0])
def test_roi_align(aligned, sampling_ratio):
    tp.manual_seed(7)
    x = rand(2, 3, 16, 16, seed=7)
    rois = tp.tensor([
        [0.0, 1.0, 2.0, 9.0, 11.0],
        [1.0, 3.0, 4.0, 12.0, 13.0],
        [0.0, 0.5, 0.5, 15.5, 15.5],
    ])
    got = tp.roi_align(x.to("npu"), rois.to("npu"), 0.5, 4, 4, sampling_ratio, aligned)
    want = tp.roi_align(x, rois, 0.5, 4, 4, sampling_ratio, aligned)
    close(got, want, 1e-4, f"roi_align aligned={aligned} ratio={sampling_ratio}")


def test_roi_align_empty_boxes():
    x = rand(1, 2, 8, 8, seed=8)
    rois = tp.zeros((0, 5)).to(tp.float32)
    got = tp.roi_align(x.to("npu"), rois.to("npu"), 1.0, 3, 3, 2, False)
    want = tp.roi_align(x, rois, 1.0, 3, 3, 2, False)
    close(got, want, 1e-4, "roi_align empty")