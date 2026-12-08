#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the quantizer conversion entries.

The metadata entries do no device work, so the timed body is ``dequantize``,
which reads the integer codes as floats and applies the affine shift.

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
    return statistics.median(times)


def report(name, npu_ms, cpu_ms):
    speedup = cpu_ms / npu_ms if npu_ms > 0 else float("inf")
    print(f"  {name:34s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    tp.manual_seed(0)
    x = tp.randn(2048, 2048).to(tp.float32)

    host = tp.quantize_per_tensor(x, 0.05, 3, tp.qint8)
    dev = host.to("npu")

    npu_ms = bench(lambda t: tp.dequantize(t), dev)
    cpu_ms = bench(lambda t: tp.dequantize(t), host)
    report("dequantize.self (2048^2)", npu_ms, cpu_ms)

    npu_ms = bench(lambda t: tp.int_repr(t), dev)
    cpu_ms = bench(lambda t: tp.int_repr(t), host)
    report("int_repr (2048^2)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()