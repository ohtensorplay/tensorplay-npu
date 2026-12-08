#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the elementwise ternary select.

Measures wall-clock time for the scalar-scalar select over a condition
tensor.  Run on the remote dev env with CANN sourced.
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
    print(f"  {name:32s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    cond = (tp.arange(1 << 20) % 2 == 0).to(tp.bool)
    cond_cpu = cond.cpu()
    cond_npu = cond.to("npu")
    npu_ms, _ = bench(tp._C.where, cond_npu, 1.0, 2.0)
    cpu_ms, _ = bench(tp._C.where, cond_cpu, 1.0, 2.0)
    report("where.Scalar(1M)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()