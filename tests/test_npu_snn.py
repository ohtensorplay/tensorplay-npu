"""Tests for the spiking-neuron surrogate gradients.

Every surrogate id is compared against the host expression on the same values.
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


def close(actual, expected, tol=1e-5, name="value"):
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


def rand(*shape, seed=0, dtype=tp.float32):
    tp.manual_seed(seed)
    return (tp.randn(*shape) * 2.0).to(dtype)


PARAMS = (1.5, 0.7, 2.0, 0.1, 5, 1.3)


@pytest.mark.parametrize("surrogate", range(15))
def test_snn_surrogate_grad(surrogate):
    x = rand(4, 7, seed=surrogate)
    got = tp._C.snn_surrogate_grad(x.to("npu"), surrogate, *PARAMS)
    want = tp._C.snn_surrogate_grad(x, surrogate, *PARAMS)
    close(got, want, 1e-5, f"snn_surrogate_grad id={surrogate}")


@pytest.mark.parametrize("surrogate", [0, 1, 3, 11, 14])
def test_snn_surrogate_grad_half(surrogate):
    x = rand(4, 7, seed=20 + surrogate, dtype=tp.float16)
    got = tp._C.snn_surrogate_grad(x.to("npu"), surrogate, *PARAMS)
    want = tp._C.snn_surrogate_grad(x, surrogate, *PARAMS)
    close(got, want, 2e-2, f"snn_surrogate_grad half id={surrogate}")

def _state_inputs(seed, shape=(4, 3, 5), dtype=tp.float32):
    tp.manual_seed(seed)
    t, b, d = shape
    x = (tp.randn(t, b, d) * 1.5).to(dtype)
    v = tp.randn(b, d).to(dtype)
    decay = (tp.rand(b, d) * 0.5 + 0.5).to(dtype)
    threshold = (tp.rand(b, d) * 0.7 + 0.3).to(dtype)
    reset = tp.randn(b, d).to(dtype)
    return x, v, decay, threshold, reset


@pytest.mark.parametrize("with_reset", [False, True])
def test_snn_lif_step(with_reset):
    x, v, decay, threshold, reset = _state_inputs(31 + int(with_reset))
    v_in = x[0].clone()
    vr = reset if with_reset else None
    got_s, got_v = tp._C.snn_lif_step(
        x[0].to("npu"), v_in.to("npu"), decay.to("npu"), threshold.to("npu"),
        vr.to("npu") if with_reset else None, 1, 1.5, False)
    want_s, want_v = tp._C.snn_lif_step(x[0], v_in, decay, threshold, vr, 1, 1.5, False)
    close(got_s, want_s, 1e-5, "snn_lif_step spike")
    close(got_v, want_v, 1e-5, "snn_lif_step v_new")


@pytest.mark.parametrize("with_reset", [False, True])
def test_snn_lif_seq(with_reset):
    x, v, decay, threshold, reset = _state_inputs(41 + int(with_reset))
    vr = reset if with_reset else None
    got_s, got_v, got_seq = tp._C.snn_lif_seq(
        x.to("npu"), v.to("npu"), decay.to("npu"), threshold.to("npu"),
        vr.to("npu") if with_reset else None, 1, 1.5, False)
    want_s, want_v, want_seq = tp._C.snn_lif_seq(x, v, decay, threshold, vr, 1, 1.5, False)
    close(got_s, want_s, 1e-5, "snn_lif_seq spikes")
    close(got_v, want_v, 1e-5, "snn_lif_seq v_final")
    close(got_seq, want_seq, 1e-5, "snn_lif_seq v_seq")


def test_snn_lif_seq_broadcast():
    x, v, _, threshold, reset = _state_inputs(51)
    decay = tp.tensor(0.7)
    v_init = v[:1]
    got = tp._C.snn_lif_seq(
        x.to("npu"), v_init.to("npu"), decay.to("npu"), threshold[:1].to("npu"),
        reset[:1].to("npu"), 1, 1.5, False)
    want = tp._C.snn_lif_seq(x, v_init, decay, threshold[:1], reset[:1], 1, 1.5, False)
    for g, w, name in zip(got, want, ("spikes", "v_final", "v_seq")):
        close(g, w, 1e-5, f"snn_lif_seq broadcast {name}")
