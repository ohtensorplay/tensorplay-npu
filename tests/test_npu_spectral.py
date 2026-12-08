"""Tests for the real-input FFT and the short-time transform.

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
    if got.is_complex():
        err = (got - want).abs().max().item()
        scale = want.abs().max().item()
    else:
        got = got.to(tp.float64)
        want = want.to(tp.float64)
        err = (got - want).abs().max().item()
        scale = want.abs().max().item()
    assert err <= tol or (scale > 0 and err / scale <= tol), (
        f"{name}: max error {err} on scale {scale} (tolerance {tol})")


def rand(*shape, seed=0, dtype=tp.float32):
    tp.manual_seed(seed)
    return tp.randn(*shape).to(dtype)


@pytest.mark.parametrize("dim", [-1, 0])
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_rfft(dim, norm):
    x = rand(6, 10, seed=1)
    got = tp.fft_rfft(x.to("npu"), -1, dim, norm)
    want = tp.fft_rfft(x, -1, dim, norm)
    close(got, want, 1e-4, f"fft_rfft dim={dim} norm={norm}")


def test_fft_rfft_padded_length():
    x = rand(4, 12, seed=2)
    got = tp.fft_rfft(x.to("npu"), 8, -1, "backward")
    want = tp.fft_rfft(x, 8, -1, "backward")
    close(got, want, 1e-4, "fft_rfft length 8")


@pytest.mark.parametrize("return_complex", [True, False])
@pytest.mark.parametrize("center", [True, False])
def test_stft(return_complex, center):
    tp.manual_seed(3)
    x = tp.randn(2, 64).to(tp.float32)
    window = tp.hann_window(16).to(tp.float32)
    got = tp.stft(x.to("npu"), 16, 4, 16, window.to("npu"), center,
                  "reflect", False, True, return_complex)
    want = tp.stft(x, 16, 4, 16, window, center, "reflect", False, True, return_complex)
    close(got, want, 1e-4, f"stft complex={return_complex} center={center}")


def test_stft_short_window():
    tp.manual_seed(4)
    x = tp.randn(48).to(tp.float32)
    window = tp.hann_window(8).to(tp.float32)
    got = tp.stft(x.to("npu"), 16, 4, 8, window.to("npu"), True,
                  "reflect", True, True, True)
    want = tp.stft(x, 16, 4, 8, window, True, "reflect", True, True, True)
    close(got, want, 1e-4, "stft short window")