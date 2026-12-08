#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the power-sum reduction.

Measures wall-clock time for representative workloads on both devices,
showing the speedup ratio.  Run on the remote dev env with CANN sourced.
"""

import time
import statistics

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
    print(f"  {name:36s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    x = tp.randn(8, 512, 512, device="npu")
    x_cpu = x.cpu()
    for ordv, dims, keepdim in [(2.0, None, False), (2.0, [1], True),
                                (1.0, [0, 2], False)]:
        npu_ms, _ = bench(tp._C.linalg__powsum, x, ordv, dim=dims, keepdim=keepdim)
        cpu_ms, _ = bench(tp._C.linalg__powsum, x_cpu, ordv, dim=dims, keepdim=keepdim)
        report(f"linalg__powsum ord={ordv} dims={dims}", npu_ms, cpu_ms)

    tp.manual_seed(0)
    inv = tp.randn(8, 8)
    inv_npu = inv.to("npu")
    npu_ms, _ = bench(tp._C.linalg_tensorinv, inv_npu, 1)
    cpu_ms, _ = bench(tp._C.linalg_tensorinv, inv, 1)
    report("linalg_tensorinv(8,8)", npu_ms, cpu_ms)

    a = tp.randn(64, 64)
    b = tp.randn(64)
    a_npu, b_npu = a.to("npu"), b.to("npu")
    npu_ms, _ = bench(tp._C.linalg_tensorsolve, a_npu, b_npu, None)
    cpu_ms, _ = bench(tp._C.linalg_tensorsolve, a, b, None)
    report("linalg_tensorsolve(64,64)", npu_ms, cpu_ms)

    polar = tp.randn(2, 64, 64)
    polar_npu = polar.to("npu")
    npu_ms, _ = bench(tp._C.linalg_polar, polar_npu)
    cpu_ms, _ = bench(tp._C.linalg_polar, polar)
    report("linalg_polar(2,64,64)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()