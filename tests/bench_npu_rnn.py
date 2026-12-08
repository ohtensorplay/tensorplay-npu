#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the multi-layer recurrent networks.

Run on the remote dev env with CANN sourced.
"""

import statistics
import time

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()


def bench(fn, *args, warmup=3, iters=20):
    for _ in range(warmup):
        fn(*args)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def report(name, npu_ms, cpu_ms):
    speedup = cpu_ms / npu_ms if npu_ms > 0 else float("inf")
    print(f"  {name:34s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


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

    cpu_ms = bench(lambda: tp.gru(x, [h0], gru_params, True, layers, 0.0, False, False, False))
    npu_ms = bench(lambda: tp.gru(dev(x), [dev(h0)], [dev(p) for p in gru_params], True, layers,
                                  0.0, False, False, False))
    report("gru (T=32,N=16,H=256,L=3)", npu_ms, cpu_ms)

    cpu_ms = bench(lambda: tp.lstm(x, [h0, c0], lstm_params, True, layers, 0.0, False, False,
                                   False))
    npu_ms = bench(lambda: tp.lstm(dev(x), [dev(h0), dev(c0)],
                                   [dev(p) for p in lstm_params], True, layers, 0.0, False,
                                   False, False))
    report("lstm (T=32,N=16,H=256,L=3)", npu_ms, cpu_ms)

    rnn_params = make_params(1, 3)
    for name in ("rnn_relu", "rnn_tanh"):
        fn = getattr(tp, name)
        cpu_ms = bench(lambda: fn(x, [h0], rnn_params, True, layers, 0.0, False, False, False))
        npu_ms = bench(lambda: fn(dev(x), [dev(h0)], [dev(p) for p in rnn_params], True,
                                  layers, 0.0, False, False, False))
        report(name + " (T=32,N=16,H=256,L=3)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()