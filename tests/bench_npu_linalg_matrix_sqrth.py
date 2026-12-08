#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the principal square root.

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
    batch, d = 32, 128
    b = tp.randn(batch, d, d).to(tp.float32)
    a = b @ b.transpose(-2, -1) + tp.eye(d).to(tp.float32) * 2.0
    an = a.to("npu")

    cpu_ms = bench(lambda x: tp.linalg_matrix_sqrth(x), a)
    npu_ms = bench(lambda x: tp.linalg_matrix_sqrth(x), an)
    report(f"linalg_matrix_sqrth (32 x {d}^2)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()