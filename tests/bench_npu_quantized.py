#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the quantized operator family.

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


def quantize(t, scale, zero_point):
    return tp.quantize_per_tensor(t.to(tp.float32), scale, zero_point, tp.qint8)


def main():
    tp.manual_seed(0)

    a = quantize(tp.randn(1024, 1024) + 2.0, 0.05, 4)
    b = quantize(tp.randn(1024, 1024) + 1.5, 0.05, -3)
    an, bn = a.to("npu"), b.to("npu")
    cpu_ms = bench(lambda x, y: tp.quantized_add(x, y, 0.05, 4, 0.05, -3, 0.1, 0), a, b)
    npu_ms = bench(lambda x, y: tp.quantized_add(x, y, 0.05, 4, 0.05, -3, 0.1, 0), an, bn)
    report("quantized_add (1024x1024)", npu_ms, cpu_ms)

    cpu_ms = bench(lambda x: tp.quantized_relu(x), a)
    npu_ms = bench(lambda x: tp.quantized_relu(x), an)
    report("quantized_relu (1024x1024)", npu_ms, cpu_ms)

    xin = quantize(tp.randn(512, 512, 4), 0.05, 3)
    w = quantize(tp.randn(512, 512, 3, 3), 0.05, 0)
    xin_n, w_n = xin.to("npu"), w.to("npu")
    args = (0.05, 3, 0.05, 0, 0.1, 0, [1, 1], [1, 1], [1, 1], 1)
    cpu_ms = bench(lambda x, y: tp.quantized_conv2d(x, y, None, *args), xin, w)
    npu_ms = bench(lambda x, y: tp.quantized_conv2d(x, y, None, *args), xin_n, w_n)
    report("quantized_conv2d (512x512x4x3x3)", npu_ms, cpu_ms)

    act = quantize(tp.randn(4096, 4096), 0.05, 3)
    ls = tp.tensor([0.05] * 4096)
    lz = tp.zeros((4096,), dtype=tp.int64)
    wl = quantize(tp.randn(4096, 4096), 0.05, 0)
    act_n, wl_n, ls_n, lz_n = act.to("npu"), wl.to("npu"), ls.to("npu"), lz.to("npu")
    cpu_ms = bench(lambda x, y, s, z: tp.quantized_linear(x, y, 0.05, 3, s, z, None, 0.1, 0),
                   act, wl, ls, lz)
    npu_ms = bench(lambda x, y, s, z: tp.quantized_linear(x, y, 0.05, 3, s, z, None, 0.1, 0),
                   act_n, wl_n, ls_n, lz_n)
    report("quantized_linear (4096x4096)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()