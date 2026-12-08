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

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()