#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the aligned region pooling.

Run on the remote dev env with CANN sourced.
"""

import statistics
import time

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()


def bench(fn, *args, warmup=5, iters=50):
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
    x = tp.randn(8, 256, 56, 56).to(tp.float32)
    tp.manual_seed(1)
    rois = tp.cat([
        tp.randint(0, 8, (256, 1)).to(tp.float32),
        tp.rand(256, 4).to(tp.float32) * 56.0,
    ], dim=1)
    xn, rn = x.to("npu"), rois.to("npu")

    for aligned in (False, True):
        cpu_ms = bench(lambda a, r: tp.roi_align(a, r, 0.25, 7, 7, 2, aligned), x, rois)
        npu_ms = bench(lambda a, r: tp.roi_align(a, r, 0.25, 7, 7, 2, aligned), xn, rn)
        report(f"roi_align (256 boxes, aligned={aligned})", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()