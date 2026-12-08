#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the contraction backward helpers.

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
    mm_a = tp.randn(1024, 1024, device="npu")
    mm_b = tp.randn(1024, 1024, device="npu")
    mm_g = tp.matmul(mm_a, mm_b)
    mm_a_cpu, mm_b_cpu, mm_g_cpu = mm_a.cpu(), mm_b.cpu(), mm_g.cpu()
    npu_ms, _ = bench(tp.matmul_backward_self, mm_g, mm_a, mm_b)
    cpu_ms, _ = bench(tp.matmul_backward_self, mm_g_cpu, mm_a_cpu, mm_b_cpu)
    report("matmul_backward_self(1K)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.inner_backward_self, mm_g, mm_a, mm_b)
    cpu_ms, _ = bench(tp.inner_backward_self, mm_g_cpu, mm_a_cpu, mm_b_cpu)
    report("inner_backward_self(1K)", npu_ms, cpu_ms)

    x = tp.randn(8, 16, 32, 64, device="npu")
    g = tp.randn(32, 8, 64, 16, device="npu")
    g_cpu, x_cpu = g.cpu(), x.cpu()
    npu_ms, _ = bench(tp.permute_backward, g, x, [2, 0, 3, 1])
    cpu_ms, _ = bench(tp.permute_backward, g_cpu, x_cpu, [2, 0, 3, 1])
    report("permute_backward(8x16x32x64)", npu_ms, cpu_ms)

    lists = [tp.randn(1024, 1024, device="npu") for _ in range(4)]
    lists_cpu = [t.cpu() for t in lists]
    npu_ms, _ = bench(tp._foreach_pow, 2.0, lists)
    cpu_ms, _ = bench(tp._foreach_pow, 2.0, lists_cpu)
    report("_foreach_pow.ScalarAndTensor(4M)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp._foreach_clone, lists)
    cpu_ms, _ = bench(tp._foreach_clone, lists_cpu)
    report("_foreach_clone(4M)", npu_ms, cpu_ms)

    gg = tp.randn(4096, 1024, device="npu")
    grad = tp.randn(4096, 1024, device="npu")
    mask = tp.rand(4096, 1024, device="npu") > 0.0
    gg_cpu, grad_cpu, mask_cpu = gg.cpu(), grad.cpu(), mask.cpu()
    npu_ms, _ = bench(tp.native_dropout_double_backward, gg, grad, mask, 2.0)
    cpu_ms, _ = bench(tp.native_dropout_double_backward, gg_cpu, grad_cpu, mask_cpu, 2.0)
    report("native_dropout_double_backward", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()