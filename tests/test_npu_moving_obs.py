"""Tests for the fused moving-average observer on the device.

The observer keeps its running range on the device, so the state tensors are
checked alongside the fake-quantized output: after a step the running extremes
carry the observed values folded in by the averaging constant, and the affine
parameters the value path reads are the ones derived from that range.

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

INF = float("inf")


def close(actual, expected, tol=1e-6, name="value"):
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    assert err <= tol, f"{name}: max error {err} (tolerance {tol})"


def identical(actual, expected, name="value"):
    assert actual.cpu().equal(expected.cpu()), f"{name} differs"


def rand(*shape, seed=0):
    tp.manual_seed(seed)
    return tp.randn(*shape) * 10


def make_state(channels, dev):
    running_min = tp.full((channels,), INF, dtype=tp.float32)
    running_max = tp.full((channels,), -INF, dtype=tp.float32)
    scale = tp.zeros((channels,), dtype=tp.float32)
    zero_point = tp.zeros((channels,), dtype=tp.int64)
    if dev:
        running_min = running_min.to("npu")
        running_max = running_max.to("npu")
        scale = scale.to("npu")
        zero_point = zero_point.to("npu")
    return [running_min, running_max, scale, zero_point]


def flags(observe, fake_quant, dev):
    on = tp.tensor([1 if observe else 0], dtype=tp.int32)
    fq = tp.tensor([1 if fake_quant else 0], dtype=tp.int32)
    if dev:
        on = on.to("npu")
        fq = fq.to("npu")
    return on, fq


def run(x, dev, per_row, observe, fake_quant, ch_axis=0, symmetric=False, avg=0.1,
        helper=False):
    channels = x.size(ch_axis) if per_row else 1
    st = make_state(channels, dev)
    on, fq = flags(observe, fake_quant, dev)
    args = (x, on, fq, *st, avg, -128, 127, ch_axis, per_row, symmetric)
    result = (tp._fused_moving_avg_obs_fq_helper if helper
              else tp.fused_moving_avg_obs_fake_quant)(*args)
    return result, st


def host(x):
    return x.to(tp.float32)


def npu(x):
    return x.to(tp.float32).to("npu")


def dev_tensor(x, dev):
    return npu(x) if dev else host(x)


# -- per tensor -------------------------------------------------------------


def test_per_tensor_observe_and_fake_quant():
    x = rand(4, 6, seed=1)
    got, gstate = run(npu(x), True, False, True, True)
    want, wstate = run(host(x), False, False, True, True)
    close(got.cpu(), want, 1e-6, "fused output")
    for name, a, b in zip(("running_min", "running_max", "scale", "zero_point"),
                          gstate, wstate):
        close(a, b, 1e-6, name)
    # A cold range takes the observed extreme rather than blending with infinity.
    close(gstate[0], x.amin(), 1e-6, "running_min cold start")
    close(gstate[1], x.amax(), 1e-6, "running_max cold start")


def test_per_tensor_observe_only():
    x = rand(4, 6, seed=2)
    got, gstate = run(npu(x), True, False, True, False)
    want, wstate = run(host(x), False, False, True, False)
    identical(got, want, "observe-only output")
    close(gstate[0], wstate[0], 1e-6, "running_min")
    close(gstate[1], wstate[1], 1e-6, "running_max")
    # Without the fake quantization the parameters stay untouched.
    identical(gstate[2], wstate[2], "scale untouched")
    identical(gstate[3], wstate[3], "zero_point untouched")


def test_per_tensor_two_steps():
    def steps(dev):
        st = make_state(1, dev)
        out = []
        for seed in (3, 4):
            x = rand(4, 6, seed=seed)
            on, fq = flags(True, True, dev)
            out.append(tp.fused_moving_avg_obs_fake_quant(
                dev_tensor(x, dev), on, fq, *st, 0.1, -128, 127, 0, False, False))
        return out, st

    got, gstate = steps(True)
    want, wstate = steps(False)
    close(got[0].cpu(), want[0], 1e-6, "first step")
    close(got[1].cpu(), want[1], 1e-6, "second step")
    close(gstate[0], wstate[0], 1e-6, "running_min")
    close(gstate[1], wstate[1], 1e-6, "running_max")
    # The averaging constant folds the second observation into the first.
    first = npu(rand(4, 6, seed=3)).amin().item()
    second = npu(rand(4, 6, seed=4)).amin().item()
    blended = first + 0.1 * (second - first)
    assert abs(gstate[0][0].item() - blended) <= 1e-5 * max(1.0, abs(blended))


def test_per_tensor_symmetric():
    x = rand(4, 6, seed=5)
    got, gstate = run(npu(x), True, False, True, True, symmetric=True)
    want, wstate = run(host(x), False, False, True, True, symmetric=True)
    close(got.cpu(), want, 1e-6, "symmetric output")
    close(gstate[2], wstate[2], 1e-6, "symmetric scale")
    identical(gstate[3], wstate[3], "symmetric zero_point")


# -- per channel ------------------------------------------------------------


def test_per_channel_2d():
    x = rand(5, 4, seed=6)
    got, gstate = run(npu(x), True, True, True, True, ch_axis=0)
    want, wstate = run(host(x), False, True, True, True, ch_axis=0)
    close(got.cpu(), want, 1e-6, "per-channel output")
    for name, a, b in zip(("running_min", "running_max", "scale", "zero_point"),
                          gstate, wstate):
        close(a, b, 1e-6, name)
    close(gstate[0], x.amin(dim=1), 1e-6, "running_min per row")


def test_per_channel_4d():
    x = rand(2, 3, 4, 5, seed=7)
    got, gstate = run(npu(x), True, True, True, True, ch_axis=1)
    want, wstate = run(host(x), False, True, True, True, ch_axis=1)
    close(got.cpu(), want, 1e-6, "per-channel output")
    for name, a, b in zip(("running_min", "running_max", "scale", "zero_point"),
                          gstate, wstate):
        close(a, b, 1e-6, name)
    close(gstate[0], x.permute(1, 0, 2, 3).reshape(3, -1).amin(dim=1), 1e-6,
          "running_min per channel")


# -- mask -------------------------------------------------------------------


def test_helper_mask():
    x = rand(4, 6, seed=8)
    got, (gout, gmask) = run(npu(x), True, False, True, True, helper=True)
    want, (wout, wmask) = run(host(x), False, False, True, True, helper=True)
    close(gout.cpu(), wout, 1e-6, "helper output")
    assert gmask.dtype == tp.bool, gmask.dtype
    assert gmask.cpu().equal(wmask), "helper mask differs"


# -- empty input ------------------------------------------------------------


def test_empty_input():
    x = tp.zeros((0, 3), dtype=tp.float32)
    got = tp.fused_moving_avg_obs_fake_quant(
        x.to("npu"), tp.tensor([1], dtype=tp.int32).to("npu"),
        tp.tensor([1], dtype=tp.int32).to("npu"),
        tp.full((1,), INF, dtype=tp.float32).to("npu"),
        tp.full((1,), -INF, dtype=tp.float32).to("npu"),
        tp.zeros((1,), dtype=tp.float32).to("npu"),
        tp.zeros((1,), dtype=tp.int64).to("npu"),
        0.1, -128, 127, 0, False, False)
    assert tuple(got.shape) == (0, 3)
    assert got.cpu().equal(x)
