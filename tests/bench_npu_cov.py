#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the covariance and correlation.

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
    print(f"  {name:28s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    tp.manual_seed(0)
    x = tp.randn(4096, 64)
    x_npu = x.to("npu")
    npu_ms, _ = bench(tp._C.cov, x_npu, 1)
    cpu_ms, _ = bench(tp._C.cov, x, 1)
    report("cov(4096x64)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._C.corrcoef, x_npu)
    cpu_ms, _ = bench(tp._C.corrcoef, x)
    report("corrcoef(4096x64)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()