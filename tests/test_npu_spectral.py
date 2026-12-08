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


def crand(*shape, seed=0):
    tp.manual_seed(seed)
    return tp.complex(tp.randn(*shape).to(tp.float32), tp.randn(*shape).to(tp.float32))


@pytest.mark.parametrize("dim", [-1, 0])
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_fft(dim, norm):
    x = crand(6, seed=5)
    got = tp.fft_fft(x.to("npu"), -1, dim, norm)
    want = tp.fft_fft(x, -1, dim, norm)
    close(got, want, 1e-4, f"fft_fft dim={dim} norm={norm}")


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_ifft(norm):
    x = crand(6, seed=6)
    got = tp.fft_ifft(x.to("npu"), -1, -1, norm)
    want = tp.fft_ifft(x, -1, -1, norm)
    close(got, want, 1e-4, f"fft_ifft norm={norm}")


def test_fft_fft_padded_length():
    x = crand(7, seed=7)
    got = tp.fft_fft(x.to("npu"), 10, -1, "backward")
    want = tp.fft_fft(x, 10, -1, "backward")
    close(got, want, 1e-4, "fft_fft length 10")


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_irfft(norm):
    r = rand(7, seed=8)
    half = tp.fft_rfft(r, -1, -1, norm)
    got = tp.fft_irfft(half.to("npu"), -1, -1, norm)
    want = tp.fft_irfft(half, -1, -1, norm)
    close(got, want, 1e-4, f"fft_irfft norm={norm}")


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_fft2(norm):
    x = crand(4, 5, seed=9)
    got = tp.fft_fft2(x.to("npu"), None, [-2, -1], norm)
    want = tp.fft_fft2(x, None, [-2, -1], norm)
    close(got, want, 1e-4, f"fft_fft2 norm={norm}")


def test_fft_ifft2():
    x = crand(4, 5, seed=10)
    got = tp.fft_ifft2(x.to("npu"), None, [-2, -1], "backward")
    want = tp.fft_ifft2(x, None, [-2, -1], "backward")
    close(got, want, 1e-4, "fft_ifft2")


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_rfft2(norm):
    x = rand(4, 5, seed=11)
    got = tp.fft_rfft2(x.to("npu"), None, [-2, -1], norm)
    want = tp.fft_rfft2(x, None, [-2, -1], norm)
    close(got, want, 1e-4, f"fft_rfft2 norm={norm}")


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_irfft2(norm):
    x = rand(4, 6, seed=12)
    half = tp.fft_rfft2(x, None, [-2, -1], norm)
    got = tp.fft_irfft2(half.to("npu"), None, [-2, -1], norm)
    want = tp.fft_irfft2(half, None, [-2, -1], norm)
    close(got, want, 1e-4, f"fft_irfft2 norm={norm}")


# -- adjoints ---------------------------------------------------------------

@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_c2c_backward(norm):
    self = crand(6, seed=20)
    grad = crand(6, seed=21)
    for name in ("fft_fft_backward", "fft_ifft_backward"):
        got = getattr(tp, name)(grad.to("npu"), self.to("npu"), -1, norm)
        want = getattr(tp, name)(grad, self, -1, norm)
        close(got, want, 1e-4, f"{name} norm={norm}")


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft_onesided_backward(norm):
    self = rand(6, seed=22)
    grad = crand(4, seed=23)
    got = tp.fft_rfft_backward(grad.to("npu"), self.to("npu"), -1, norm)
    want = tp.fft_rfft_backward(grad, self, -1, norm)
    close(got, want, 1e-4, f"fft_rfft_backward norm={norm}")

    rgrad = rand(6, seed=24)
    got = tp.fft_irfft_backward(rgrad.to("npu"), grad.to("npu"), -1, norm)
    want = tp.fft_irfft_backward(rgrad, grad, -1, norm)
    close(got, want, 1e-4, f"fft_irfft_backward norm={norm}")


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft2_c2c_backward(norm):
    self = crand(4, 5, seed=25)
    grad = crand(4, 5, seed=26)
    for name in ("fft_fft2_backward", "fft_ifft2_backward"):
        got = getattr(tp, name)(grad.to("npu"), self.to("npu"), None, [-2, -1], norm)
        want = getattr(tp, name)(grad, self, None, [-2, -1], norm)
        close(got, want, 1e-4, f"{name} norm={norm}")


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_fft2_onesided_backward(norm):
    self = rand(4, 6, seed=27)
    grad = crand(4, 4, seed=28)
    got = tp.fft_rfft2_backward(grad.to("npu"), self.to("npu"), None, [-2, -1], norm)
    want = tp.fft_rfft2_backward(grad, self, None, [-2, -1], norm)
    close(got, want, 1e-4, f"fft_rfft2_backward norm={norm}")

    rgrad = rand(4, 6, seed=29)
    got = tp.fft_irfft2_backward(rgrad.to("npu"), grad.to("npu"), None, [-2, -1], norm)
    want = tp.fft_irfft2_backward(rgrad, grad, None, [-2, -1], norm)
    close(got, want, 1e-4, f"fft_irfft2_backward norm={norm}")


# -- short-time reconstruction ----------------------------------------------

@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("use_window", [True, False])
def test_istft(center, use_window):
    x = rand(2, 64, seed=30)
    window = tp.hann_window(16).to(tp.float32) if use_window else None
    spec = tp.stft(x, 16, 4, 16, window, center, "reflect", False, True, True)
    wnpu = window.to("npu") if window is not None else None
    got = tp.istft(spec.to("npu"), 16, 4, 16, wnpu, center, False, True, 64, False)
    want = tp.istft(spec, 16, 4, 16, window, center, False, True, 64, False)
    close(got, want, 1e-4, f"istft center={center} window={use_window}")


@pytest.mark.parametrize("pad_mode", ["reflect", "constant"])
@pytest.mark.parametrize("shape", [(64,), (2, 64)])
def test_stft_backward(pad_mode, shape):
    x = rand(*shape, seed=31)
    window = tp.hann_window(16).to(tp.float32)
    spec = tp.stft(x, 16, 4, 16, window, True, pad_mode, False, True, True)
    grad = crand(*tuple(spec.shape), seed=32)
    got = tp.stft_backward(grad.to("npu"), x.to("npu"), 16, 4, 16,
                           window.to("npu"), True, pad_mode, False, True)
    want = tp.stft_backward(grad, x, 16, 4, 16, window, True, pad_mode, False, True)
    close(got, want, 1e-4, f"stft_backward pad={pad_mode} shape={shape}")


def test_stft_backward_unpadded():
    x = rand(64, seed=33)
    window = tp.hann_window(16).to(tp.float32)
    spec = tp.stft(x, 16, 4, 16, window, False, "constant", False, True, True)
    grad = crand(*tuple(spec.shape), seed=34)
    got = tp.stft_backward(grad.to("npu"), x.to("npu"), 16, 4, 16,
                           window.to("npu"), False, "constant", False, True)
    want = tp.stft_backward(grad, x, 16, 4, 16, window, False, "constant", False, True)
    close(got, want, 1e-4, "stft_backward unpadded")