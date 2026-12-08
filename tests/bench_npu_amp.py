#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the loss-scale update.

Run on the remote dev env with CANN sourced.
"""

import statistics
import time

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()


def bench(fn, *args, warmup=5, iters=200, **kwargs):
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
    print(f"  {name:24s}  NPU {npu_ms:8.4f} ms  CPU {cpu_ms:8.4f} ms  "
          f"speedup {speedup:6.2f}x")


def main():
    scale = tp.tensor([8.0]).to("npu")
    tracker = tp.tensor([1], dtype=tp.int32).to("npu")
    found_inf = tp.tensor([0.0]).to("npu")
    npu_ms, _ = bench(tp._amp_update_scale_, scale, tracker, found_inf, 2.0, 0.5, 3)

    c_scale = tp.tensor([8.0])
    c_tracker = tp.tensor([1], dtype=tp.int32)
    c_inf = tp.tensor([0.0])
    cpu_ms, _ = bench(tp._amp_update_scale_, c_scale, c_tracker, c_inf, 2.0, 0.5, 3)
    report("_amp_update_scale_", npu_ms, cpu_ms)

    print("\n" + "=" * 72)
    print("Benchmark complete.")
    print("=" * 72)


if __name__ == "__main__":
    main()