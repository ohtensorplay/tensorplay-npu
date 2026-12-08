#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the spiking-neuron surrogate
gradients.

Run on the remote dev env with CANN sourced.
"""

import statistics
import time

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()


def bench(fn, *args, warmup=5, iters=50, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), statistics.stdev(times)


def report(name, npu_ms, cpu_ms):
    speedup = cpu_ms / npu_ms if npu_ms > 0 else float("inf")
    print(f"  {name:32s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    tp.manual_seed(0)
    x = tp.randn(1024, 4096)
    x_npu = x.to("npu")
    params = (1.5, 0.7, 2.0, 0.1, 5, 1.3)
    for surrogate in (0, 1, 14):
        npu_ms, _ = bench(tp._C.snn_surrogate_grad, x_npu, surrogate, *params)
        cpu_ms, _ = bench(tp._C.snn_surrogate_grad, x, surrogate, *params)
        report(f"snn_surrogate_grad id={surrogate}", npu_ms, cpu_ms)

    t, b, d = 64, 512, 256
    x = tp.randn(t, b, d)
    v = tp.randn(b, d)
    decay = tp.rand(b, d) * 0.5 + 0.5
    threshold = tp.rand(b, d) * 0.7 + 0.3
    reset = tp.randn(b, d)
    x_npu = x.to("npu")
    v_npu = v.to("npu")
    d_npu = decay.to("npu")
    th_npu = threshold.to("npu")
    r_npu = reset.to("npu")
    npu_ms, _ = bench(tp._C.snn_lif_step, x_npu[0], v_npu, d_npu, th_npu, r_npu)
    cpu_ms, _ = bench(tp._C.snn_lif_step, x[0], v, decay, threshold, reset)
    report("snn_lif_step", npu_ms, cpu_ms)
    npu_ms, _ = bench(tp._C.snn_lif_seq, x_npu, v_npu, d_npu, th_npu, r_npu)
    cpu_ms, _ = bench(tp._C.snn_lif_seq, x, v, decay, threshold, reset)
    report("snn_lif_seq", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()