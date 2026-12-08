#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the depthwise three-dimensional
convolution.

The host lacks a depthwise kernel, so its timing is the grouped volume
convolution with one group per channel.  Run on the remote dev env with CANN
sourced.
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
    x = tp.randn(2, 8, 8, 16, 16)
    w = tp.randn(8, 1, 3, 3, 3)
    b = tp.randn(8)
    args = (([1, 1, 1]), ([1, 1, 1]), ([1, 1, 1]))
    xn, wn, bn = x.to("npu"), w.to("npu"), b.to("npu")
    npu_ms, _ = bench(tp._C.conv_depthwise3d, xn, wn, [3, 3, 3], bn, *args)
    cpu_ms, _ = bench(tp._C.conv3d, x, w, b, *args, x.size(-4))
    report("conv_depthwise3d(2,8,8,16,16)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()