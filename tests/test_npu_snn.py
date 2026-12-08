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