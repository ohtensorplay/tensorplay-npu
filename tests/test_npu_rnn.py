"""Tests for the multi-layer recurrent networks.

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
    return tp.randn(*shape).to(tp.float32) * 0.3


def gru_params(layers, dirs, h, feat, seed):
    tp.manual_seed(seed)
    params = []
    size_in = feat
    for layer in range(layers):
        for _ in range(dirs):
            params.append(rand(3 * h, size_in, seed=seed + len(params)))
            params.append(rand(3 * h, h, seed=seed + len(params)))
            params.append(rand(3 * h, seed=seed + len(params)))
            params.append(rand(3 * h, seed=seed + len(params)))
        size_in = dirs * h
    return params


def lstm_params(layers, dirs, h, feat, seed):
    tp.manual_seed(seed)
    params = []
    size_in = feat
    for layer in range(layers):
        for _ in range(dirs):
            params.append(rand(4 * h, size_in, seed=seed + len(params)))
            params.append(rand(4 * h, h, seed=seed + len(params)))
            params.append(rand(4 * h, seed=seed + len(params)))
            params.append(rand(4 * h, seed=seed + len(params)))
        size_in = dirs * h
    return params


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("batch_first", [False, True])
def test_gru(bidirectional, batch_first):
    steps, batch, feat, h = 5, 3, 4, 6
    layers, dirs = 2, 2 if bidirectional else 1
    x = rand(steps, batch, feat, seed=1)
    if batch_first:
        x = x.transpose(0, 1).contiguous()
    h0 = rand(layers * dirs, batch, h, seed=2)
    params = gru_params(layers, dirs, h, feat, seed=10)

    def call(device):
        dev = (lambda t: t.to(device))
        return tp.gru(dev(x), [dev(h0)], [dev(p) for p in params], True, layers, 0.0,
                      False, bidirectional, batch_first)

    got = call("npu")
    want = call("cpu")
    close(got[0], want[0], 1e-4, "gru output")
    close(got[1], want[1], 1e-4, "gru h_n")


@pytest.mark.parametrize("bidirectional", [False, True])
def test_lstm(bidirectional):
    steps, batch, feat, h = 4, 2, 3, 5
    layers, dirs = 2, 2 if bidirectional else 1
    x = rand(steps, batch, feat, seed=3)
    h0 = rand(layers * dirs, batch, h, seed=4)
    c0 = rand(layers * dirs, batch, h, seed=5)
    params = lstm_params(layers, dirs, h, feat, seed=20)

    def call(device):
        dev = (lambda t: t.to(device))
        return tp.lstm(dev(x), [dev(h0), dev(c0)], [dev(p) for p in params], True, layers,
                       0.0, False, bidirectional, False)

    got = call("npu")
    want = call("cpu")
    close(got[0], want[0], 1e-4, "lstm output")
    close(got[1], want[1], 1e-4, "lstm h_n")
    close(got[2], want[2], 1e-4, "lstm c_n")


def rnn_params(layers, dirs, h, feat, seed):
    tp.manual_seed(seed)
    params = []
    size_in = feat
    for layer in range(layers):
        for _ in range(dirs):
            params.append(rand(h, size_in, seed=seed + len(params)))
            params.append(rand(h, h, seed=seed + len(params)))
            params.append(rand(h, seed=seed + len(params)))
            params.append(rand(h, seed=seed + len(params)))
        size_in = dirs * h
    return params


@pytest.mark.parametrize("name", ["rnn_relu", "rnn_tanh"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_vanilla_rnn(name, bidirectional):
    steps, batch, feat, h = 5, 3, 4, 6
    layers, dirs = 2, 2 if bidirectional else 1
    x = rand(steps, batch, feat, seed=7)
    h0 = rand(layers * dirs, batch, h, seed=8)
    params = rnn_params(layers, dirs, h, feat, seed=30)
    fn = getattr(tp, name)

    def call(device):
        dev = (lambda t: t.to(device))
        return fn(dev(x), [dev(h0)], [dev(p) for p in params], True, layers, 0.0,
                  False, bidirectional, False)

    got = call("npu")
    want = call("cpu")
    close(got[0], want[0], 1e-4, name + " output")
    close(got[1], want[1], 1e-4, name + " h_n")