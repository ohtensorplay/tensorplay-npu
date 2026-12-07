#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for newly added operators.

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
    from tensorplay.nn import functional as F

    print("=" * 80)
    print("NPU vs CPU performance benchmark — newly added operators")
    print("=" * 80)

    # 1. Unary ops (sin, cos, exp, log)
    print("\n[1] Unary elementwise (1024x1024)")
    for op_name in ["sin", "cos", "exp", "log"]:
        x = tp.randn(1024, 1024, device="npu")
        x_cpu = x.cpu()
        npu_ms, _ = bench(getattr(tp, op_name), x)
        cpu_ms, _ = bench(getattr(tp, op_name), x_cpu)
        report(f"{op_name}(1024x1024)", npu_ms, cpu_ms)

    # 2. Reductions (max, min, prod, var, std)
    print("\n[2] Reductions (1024x1024)")
    for op_name in ["max", "min", "prod"]:
        x = tp.randn(1024, 1024, device="npu")
        x_cpu = x.cpu()
        npu_ms, _ = bench(getattr(tp, op_name), x)
        cpu_ms, _ = bench(getattr(tp, op_name), x_cpu)
        report(f"{op_name}(1024x1024)", npu_ms, cpu_ms)

    x = tp.randn(1024, 1024, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(tp.var, x)
    cpu_ms, _ = bench(tp.var, x_cpu)
    report("var(1024x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.std, x)
    cpu_ms, _ = bench(tp.std, x_cpu)
    report("std(1024x1024)", npu_ms, cpu_ms)

    # 3. Comparisons
    print("\n[3] Elementwise comparisons (1024x1024)")
    a = tp.randn(1024, 1024, device="npu")
    b = tp.randn(1024, 1024, device="npu")
    a_cpu, b_cpu = a.cpu(), b.cpu()
    npu_ms, _ = bench(tp.eq, a, b)
    cpu_ms, _ = bench(tp.eq, a_cpu, b_cpu)
    report("eq(1024x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.maximum, a, b)
    cpu_ms, _ = bench(tp.maximum, a_cpu, b_cpu)
    report("maximum(1024x1024)", npu_ms, cpu_ms)

    # 4. conv2d
    print("\n[4] conv2d (8,3,128,128) <- (32,3,3,3)")
    x = tp.randn(8, 3, 128, 128, device="npu")
    w = tp.randn(32, 3, 3, 3, device="npu")
    b = tp.randn(32, device="npu")
    x_cpu, w_cpu, b_cpu = x.cpu(), w.cpu(), b.cpu()
    npu_ms, _ = bench(F.conv2d, x, w, b)
    cpu_ms, _ = bench(F.conv2d, x_cpu, w_cpu, b_cpu)
    report("conv2d(8,3,128,128)", npu_ms, cpu_ms)

    # 5. Pooling
    print("\n[5] Pooling (8,3,128,128)")
    x = tp.randn(8, 3, 128, 128, device="npu")
    x_cpu = x.cpu()
    npu_ms, _ = bench(F.max_pool2d, x, 2, 2)
    cpu_ms, _ = bench(F.max_pool2d, x_cpu, 2, 2)
    report("max_pool2d(8,3,128,128)", npu_ms, cpu_ms)

    npu_ms, _ = bench(F.avg_pool2d, x, 2, 2)
    cpu_ms, _ = bench(F.avg_pool2d, x_cpu, 2, 2)
    report("avg_pool2d(8,3,128,128)", npu_ms, cpu_ms)

    # 6. Random
    print("\n[6] Random (1024x1024)")
    npu_ms, _ = bench(tp.rand, (1024, 1024), dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.rand, (1024, 1024), dtype=tp.float32)
    report("rand(1024x1024)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.randn, (1024, 1024), dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.randn, (1024, 1024), dtype=tp.float32)
    report("randn(1024x1024)", npu_ms, cpu_ms)

    # 7. Misc
    print("\n[7] Misc")
    npu_ms, _ = bench(tp.arange, 0, 100000, 1, dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.arange, 0, 100000, 1, dtype=tp.float32)
    report("arange(100k)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.eye, 512, dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.eye, 512, dtype=tp.float32)
    report("eye(512)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.linspace, 0, 1, 100000, dtype=tp.float32, device="npu")
    cpu_ms, _ = bench(tp.linspace, 0, 1, 100000, dtype=tp.float32)
    report("linspace(100k)", npu_ms, cpu_ms)

    # 8. cross_entropy_loss
    print("\n[8] cross_entropy_loss (batch=64, classes=1000)")
    logits = tp.randn(64, 1000, device="npu")
    targets = tp.randint(0, 1000, (64,), dtype=tp.int64, device="npu")
    logits_cpu, targets_cpu = logits.cpu(), targets.cpu()
    npu_ms, _ = bench(F.cross_entropy, logits, targets)
    cpu_ms, _ = bench(F.cross_entropy, logits_cpu, targets_cpu)
    report("cross_entropy(64,1000)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
