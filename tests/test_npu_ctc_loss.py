"""Tests for the connectionist temporal classification loss.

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
    finite = (got - want).abs()
    err = finite.max().item()
    assert err <= tol, f"{name}: max error {err} (tolerance {tol})"


def make_case(steps, batch, classes, max_target, seed=0):
    tp.manual_seed(seed)
    logits = tp.randn(steps, batch, classes)
    log_probs = logits.log_softmax(-1).contiguous()
    targets = tp.randint(1, classes, (batch, max_target))
    input_lengths = tp.full((batch,), steps, dtype=tp.int64)
    target_lengths = tp.tensor([max_target - 1] * (batch - 1) + [max_target], dtype=tp.int64)
    return log_probs, targets, input_lengths, target_lengths


@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("zero_infinity", [False, True])
def test_ctc_loss_tensor_lengths(reduction, zero_infinity):
    log_probs, targets, il, tl = make_case(6, 3, 4, 3, seed=1)
    got = tp.ctc_loss(log_probs.to("npu"), targets.to("npu"), il.to("npu"), tl.to("npu"),
                      0, reduction, zero_infinity)
    want = tp.ctc_loss(log_probs, targets, il, tl, 0, reduction, zero_infinity)
    close(got, want, 1e-4, f"ctc_loss reduction={reduction} zero={zero_infinity}")


@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_ctc_loss_list_lengths(reduction):
    log_probs, targets, il, tl = make_case(5, 2, 3, 2, seed=2)
    got = tp.ctc_loss(log_probs.to("npu"), targets.to("npu"), il.tolist(), tl.tolist(),
                      0, reduction, False)
    want = tp.ctc_loss(log_probs, targets, il.tolist(), tl.tolist(), 0, reduction, False)
    close(got, want, 1e-4, f"ctc_loss list reduction={reduction}")


def test_ctc_loss_unbatched():
    log_probs, targets, il, tl = make_case(4, 1, 3, 2, seed=3)
    log_probs = log_probs[:, 0, :]
    got = tp.ctc_loss(log_probs.to("npu"), targets.to("npu"), il.to("npu"), tl.to("npu"),
                      0, 1, False)
    want = tp.ctc_loss(log_probs, targets, il, tl, 0, 1, False)
    close(got, want, 1e-4, "ctc_loss unbatched")