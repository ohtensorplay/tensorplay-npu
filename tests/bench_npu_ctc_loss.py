#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the CTC loss.

Run on the remote dev env with CANN sourced.
"""

import statistics
import time

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()


def bench(fn, *args, warmup=3, iters=20):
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
    steps, batch, classes, targets = 200, 16, 64, 20
    log_probs = tp.randn(steps, batch, classes).log_softmax(-1).contiguous()
    tg = tp.randint(1, classes, (batch, targets))
    il = tp.full((batch,), steps, dtype=tp.int64)
    tl = tp.full((batch,), targets - 1, dtype=tp.int64)

    lpn, tgn, iln, tln = log_probs.to("npu"), tg.to("npu"), il.to("npu"), tl.to("npu")
    for reduction, name in ((0, "none"), (1, "mean"), (2, "sum")):
        cpu_ms = bench(lambda a, b, c, d: tp.ctc_loss(a, b, c, d, 0, reduction, False),
                       log_probs, tg, il, tl)
        npu_ms = bench(lambda a, b, c, d: tp.ctc_loss(a, b, c, d, 0, reduction, False),
                       lpn, tgn, iln, tln)
        report(f"ctc_loss {name} (T=200,N=16,C=64)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()