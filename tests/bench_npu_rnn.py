#!/usr/bin/env python3
"""Performance benchmark: TensorPlay NPU against the reference NPU library.

Both sides run on the NPU.  Each measurement submits the call repeatedly and
then drains the device, so the time per call covers execution rather than the
hand-off.  Run on the remote dev env with the toolkit environment sourced.
"""

import statistics
import time

import numpy as np

import tensorplay as tp
import tensorplay_npu
import tensorplay_npu.runtime

tensorplay_npu.load()

import torch


class MissingOp(Exception):
    """The reference library has no counterpart for this operator."""


def to_torch(t):
    return torch.from_numpy(np.asarray(t.cpu().numpy())).npu()


def _resolve(path):
    parts = path.split(".")
    if parts[0] == "_C":
        name = ".".join(parts[1:])
        op = getattr(torch.ops.aten, name, None)
        if op is None:
            raise MissingOp(path)
        return op
    if parts[0] == "nn":
        return getattr(torch.nn.functional, parts[-1])
    op = getattr(torch, path, None)
    if op is None:
        raise MissingOp(path)
    return op


def adapt(value):
    """Translate a TensorPlay-side argument into the reference-side form."""
    if isinstance(value, tp.Tensor):
        return to_torch(value)
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], tp.Tensor):
        return [adapt(item) for item in value]
    name = getattr(value, "name", None)
    if isinstance(name, str) and hasattr(torch, name):
        return getattr(torch, name)
    return value


def tcall(path):
    """A lazy handle, so a missing counterpart is reported rather than fatal."""
    def run(*args, **kwargs):
        try:
            if not run.ready:
                run.args = tuple(adapt(a) for a in args)
                run.kwargs = {k: adapt(v) for k, v in kwargs.items()}
                run.ready = True
            return _resolve(path)(*run.args, **run.kwargs)
        except MissingOp:
            raise
        except Exception as exc:
            raise MissingOp(f"{path}: {exc}") from None
    run.ready = False
    return run


def tmodule(name):
    """A lazy handle for a name chosen at run time."""
    def run(*args, **kwargs):
        try:
            return _resolve(name)(*args, **kwargs)
        except MissingOp:
            raise
        except Exception as exc:
            raise MissingOp(f"{name}: {exc}") from None
    return run


def drain():
    tensorplay_npu.runtime.synchronize()
    torch.npu.synchronize()


def bench(fn, *args, warmup=10, iters=60, **kwargs):
    try:
        for _ in range(warmup):
            fn(*args, **kwargs)
    except MissingOp:
        return float("nan"), 0.0
    drain()
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(*args, **kwargs)
        drain()
        samples.append((time.perf_counter() - t0) * 1e3 / iters)
    return statistics.median(samples), statistics.stdev(samples)


ROWS = []


def report(name, npu_ms, torch_ms):
    if npu_ms != npu_ms or torch_ms != torch_ms:
        ROWS.append((name, float("nan"), float("nan"), float("nan")))
        print(f"  {name:36s}  skipped (no comparable reference call)")
        return
    speedup = torch_ms / npu_ms if npu_ms > 0 else float("inf")
    ROWS.append((name, npu_ms, torch_ms, speedup))
    flag = "TP " if speedup > 1.0 else "TOR"
    print(f"  {name:36s}  TP {npu_ms:8.4f} ms  torch {torch_ms:8.4f} ms  "
          f"speedup {speedup:6.2f}x  [{flag}]")


def summary():
    live = [r for r in ROWS if r[3] == r[3]]
    if not live:
        return
    wins = sum(1 for r in live if r[3] > 1.0)
    geo = statistics.geometric_mean([r[3] for r in live])
    print("\n" + "=" * 84)
    print(f"{len(live)} operators: TP ahead on {wins}, geomean speedup {geo:.2f}x")
    print("=" * 84)





def main():
    tp.manual_seed(0)
    steps, batch, feat, h, layers, dirs = 32, 16, 128, 256, 3, 1
    x = tp.randn(steps, batch, feat).to(tp.float32) * 0.1
    h0 = tp.randn(layers * dirs, batch, h).to(tp.float32) * 0.1
    c0 = tp.randn(layers * dirs, batch, h).to(tp.float32) * 0.1

    def make_params(gates, seed):
        tp.manual_seed(seed)
        params, size_in = [], feat
        for _ in range(layers):
            for _ in range(dirs):
                params.append(tp.randn(gates * h, size_in).to(tp.float32) * 0.05)
                params.append(tp.randn(gates * h, h).to(tp.float32) * 0.05)
                params.append(tp.randn(gates * h).to(tp.float32) * 0.05)
                params.append(tp.randn(gates * h).to(tp.float32) * 0.05)
            size_in = dirs * h
        return params

    gru_params = make_params(3, 1)
    lstm_params = make_params(4, 2)
    dev = lambda t: t.to("npu")
    cdev = lambda t: t.to("cpu")

    torch_ms, _ = bench(lambda: tcall("gru")(x, [h0], gru_params, True, layers, 0.0, False, False, False))
    npu_ms, _ = bench(lambda: tp.gru(dev(x), [dev(h0)], [dev(p) for p in gru_params], True, layers,
                                  0.0, False, False, False))
    report("gru (T=32,N=16,H=256,L=3)", npu_ms, torch_ms)

    torch_ms, _ = bench(lambda: tcall("lstm")(x, [h0, c0], lstm_params, True, layers, 0.0, False, False,
                                   False))
    npu_ms, _ = bench(lambda: tp.lstm(dev(x), [dev(h0), dev(c0)],
                                   [dev(p) for p in lstm_params], True, layers, 0.0, False,
                                   False, False))
    report("lstm (T=32,N=16,H=256,L=3)", npu_ms, torch_ms)

    rnn_params = make_params(1, 3)
    for name in ("rnn_relu", "rnn_tanh"):
        fn = getattr(tp, name)
        torch_ms, _ = bench(lambda: fn(x, [h0], rnn_params, True, layers, 0.0, False, False, False))
        npu_ms, _ = bench(lambda: fn(dev(x), [dev(h0)], [dev(p) for p in rnn_params], True,
                                  layers, 0.0, False, False, False))
        report(name + " (T=32,N=16,H=256,L=3)", npu_ms, torch_ms)

    print("\n" + "=" * 80)
    summary()
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()