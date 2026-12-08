#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the permutation view and einsum.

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
    a = tp.randn(1024, 1024)
    b = tp.randn(1024, 1024)
    an, bn = a.to("npu"), b.to("npu")
    npu_ms, _ = bench(tp.einsum, "ij,jk->ik", an, bn)
    cpu_ms, _ = bench(tp.einsum, "ij,jk->ik", a, b)
    report("einsum ij,jk->ik (1024^2)", npu_ms, cpu_ms)

    x = tp.randn(1024, 1024)
    xn = x.to("npu")
    got = tp._C.permute(xn, [1, 0])
    npu_ms, _ = bench(lambda t: t.mul(t), got)
    cpu_ms, _ = bench(lambda t: t.mul(t), tp._C.permute(x, [1, 0]))
    report("permute+square (1024^2)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()