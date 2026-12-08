#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for affine quantization.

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
    print(f"  {name:34s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    tp.manual_seed(0)
    x = tp.randn(1024, 1024).to(tp.float32)
    xn = x.to("npu")

    npu_ms, _ = bench(lambda t: tp.quantize_per_tensor(t, 0.05, 3, tp.qint8), xn)
    cpu_ms, _ = bench(lambda t: tp.quantize_per_tensor(t, 0.05, 3, tp.qint8), x)
    report("quantize_per_tensor (1024^2)", npu_ms, cpu_ms)

    scales = tp.ones((1024,)).to(tp.float32) * 0.05
    zero_points = tp.zeros((1024,), dtype=tp.int32)
    xn2, sn, zn = xn, scales.to("npu"), zero_points.to("npu")
    npu_ms, _ = bench(lambda a, b, c: tp.quantize_per_channel(a, b, c, 1, tp.qint8),
                      xn2, sn, zn)
    cpu_ms, _ = bench(lambda a, b, c: tp.quantize_per_channel(a, b, c, 1, tp.qint8),
                      x, scales, zero_points)
    report("quantize_per_channel (1024^2)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()