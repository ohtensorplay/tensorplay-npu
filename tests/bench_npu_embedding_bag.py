#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the bagged embedding reduction.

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
    bags, dim, per_bag = 1024, 256, 8
    weight = tp.randn(bags, dim).to(tp.float32)
    indices = tp.randint(0, bags, (bags * per_bag,))
    offsets = tp.arange(0, bags * per_bag + 1, per_bag, dtype=tp.int64)
    wn, in_, on = weight.to("npu"), indices.to("npu"), offsets.to("npu")

    for mode, name in ((0, "sum"), (1, "mean"), (2, "max")):
        cpu_ms = bench(lambda w, i, o: tp.embedding_bag(w, i, o, False, mode, False, None, True),
                       weight, indices, offsets)
        npu_ms = bench(lambda w, i, o: tp.embedding_bag(w, i, o, False, mode, False, None, True),
                       wn, in_, on)
        report(f"embedding_bag {name} (1024x256)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()