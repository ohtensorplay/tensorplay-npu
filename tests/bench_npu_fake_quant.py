#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for pseudo-quantization.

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
    x = tp.randn(2048, 2048).to(tp.float32)
    xn = x.to("npu")

    cpu_ms = bench(lambda t: tp.fake_quantize_per_tensor_affine(t, 0.05, 3, -128, 127), x)
    npu_ms = bench(lambda t: tp.fake_quantize_per_tensor_affine(t, 0.05, 3, -128, 127), xn)
    report("fake_quant per tensor (2048^2)", npu_ms, cpu_ms)

    scale = tp.tensor([0.05] * 2048, dtype=tp.float32)
    zp = tp.zeros((2048,), dtype=tp.int32)
    sn, zn = scale.to("npu"), zp.to("npu")
    cpu_ms = bench(lambda t: tp.fake_quantize_per_channel_affine(
        t, scale, zp, 1, -128, 127), x)
    npu_ms = bench(lambda t: tp.fake_quantize_per_channel_affine(
        t, sn, zn, 1, -128, 127), xn)
    report("fake_quant per channel (2048^2)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()