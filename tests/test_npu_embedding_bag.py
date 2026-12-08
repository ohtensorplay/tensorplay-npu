"""Tests for the bagged embedding reduction.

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
    got = actual.cpu()
    want = expected.cpu()
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    if got.dtype != want.dtype:
        got = got.to(want.dtype)
    if got.is_floating_point():
        err = (got.to(tp.float64) - want.to(tp.float64)).abs().max().item()
    else:
        err = (got != want).to(tp.int64).max().item()
    assert err <= tol, f"{name}: max error {err} (tolerance {tol})"


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("include_last_offset", [False, True])
def test_embedding_bag(mode, include_last_offset):
    tp.manual_seed(11)
    weight = tp.randn(8, 4).to(tp.float32)
    indices = tp.tensor([1, 2, 3, 1, 0, 5, 6])
    offsets = tp.tensor([0, 3, 5, 7], dtype=tp.int64)
    got = tp.embedding_bag(weight.to("npu"), indices.to("npu"), offsets.to("npu"),
                           False, mode, False, None, include_last_offset)
    want = tp.embedding_bag(weight, indices, offsets, False, mode, False, None,
                            include_last_offset)
    for i, part in enumerate(("output", "offset2bag", "bag_size", "max_indices")):
        close(got[i], want[i], 1e-4, f"embedding_bag {part} mode={mode} last={include_last_offset}")


@pytest.mark.parametrize("padding_idx", [None, 0])
def test_embedding_bag_padding(padding_idx):
    tp.manual_seed(12)
    weight = tp.randn(6, 3).to(tp.float32)
    indices = tp.tensor([0, 1, 2, 0, 4])
    offsets = tp.tensor([0, 2, 5], dtype=tp.int64)
    got = tp.embedding_bag(weight.to("npu"), indices.to("npu"), offsets.to("npu"),
                           False, 0, False, None, False, padding_idx)
    want = tp.embedding_bag(weight, indices, offsets, False, 0, False, None, False, padding_idx)
    for i in range(4):
        close(got[i], want[i], 1e-4, f"embedding_bag padding output {i}")