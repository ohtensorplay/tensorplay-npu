#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the view adjoints, the reduction
gradient helpers and the like-random creation operators.

Measures wall-clock time for representative workloads on both devices,
showing the speedup ratio.  Run on the remote dev env with CANN sourced.
"""

import time
import statistics

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()


def bench(fn, *args, warmup=5, iters=50, **kwargs):
    """Time a callable; return (median_ms, std_ms)."""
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
    print(f"  {name:30s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    x = tp.randn(8, 1, 16, 1, 64, device="npu")
    g = tp.randn(8, 16, 64, device="npu")
    x_cpu, g_cpu = x.cpu(), g.cpu()
    npu_ms, _ = bench(tp.squeeze_backward, g, x)
    cpu_ms, _ = bench(tp.squeeze_backward, g_cpu, x_cpu)
    report("squeeze_backward(8x1x16x1x64)", npu_ms, cpu_ms)

    x = tp.randn(4096, 4096, device="npu")
    g = x.select(1, 1)
    x_cpu, g_cpu = x.cpu(), g.cpu()
    npu_ms, _ = bench(tp.select_backward, g, x, 1, 1)
    cpu_ms, _ = bench(tp.select_backward, g_cpu, x_cpu, 1, 1)
    report("select_backward(4096x4096)", npu_ms, cpu_ms)

    x = tp.randn(4096, 4096, device="npu")
    g = x.slice(1, 0, 2048, 1)
    x_cpu, g_cpu = x.cpu(), g.cpu()
    npu_ms, _ = bench(tp.slice_backward, g, x, 1, 0, 2048, 1)
    cpu_ms, _ = bench(tp.slice_backward, g_cpu, x_cpu, 1, 0, 2048, 1)
    report("slice_backward(4096x4096)", npu_ms, cpu_ms)

    x = tp.randn(4096, 4096, device="npu")
    g = x.mean(dim=1)
    x_cpu, g_cpu = x.cpu(), g.cpu()
    npu_ms, _ = bench(tp._C.mean_dim_backward, g, x, [1], False)
    cpu_ms, _ = bench(tp._C.mean_dim_backward, g_cpu, x_cpu, [1], False)
    report("mean_dim_backward(4096x4096)", npu_ms, cpu_ms)

    x = tp.randn(4096, 4096, device="npu")
    g = x.sum(dim=1)
    x_cpu, g_cpu = x.cpu(), g.cpu()
    npu_ms, _ = bench(tp._C._sum_dim_backward, g, x, [1], False)
    cpu_ms, _ = bench(tp._C._sum_dim_backward, g_cpu, x_cpu, [1], False)
    report("sum_dim_backward(4096x4096)", npu_ms, cpu_ms)

    x = tp.randn(4096, 1024, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.rand_like, x)
    cpu_ms, _ = bench(tp.rand_like, x_cpu)
    report("rand_like(4096x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.randn_like, x)
    cpu_ms, _ = bench(tp.randn_like, x_cpu)
    report("randn_like(4096x1024)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()