#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the grouped matrix product.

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
    groups, rows, k, n = 8, 4096, 256, 256
    a = tp.randn(rows, k).to(tp.float32)
    b = tp.randn(groups, k, n).to(tp.float32)
    step = rows // groups
    offs = tp.tensor([step * (g + 1) for g in range(groups)], dtype=tp.int32)
    an, bn, on = a.to("npu"), b.to("npu"), offs.to("npu")

    cpu_ms = bench(lambda x, y, z: tp.grouped_mm(x, y, z), a, b, offs)
    npu_ms = bench(lambda x, y, z: tp.grouped_mm(x, y, z), an, bn, on)
    report("grouped_mm (8 groups, 4096x256x256)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()