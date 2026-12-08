#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for block-wise affine quantization.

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
    return statistics.median(times), statistics.stdev(times)


def report(name, npu_ms, cpu_ms):
    speedup = cpu_ms / npu_ms if npu_ms > 0 else float("inf")
    print(f"  {name:34s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    tp.manual_seed(0)
    shape = (1024, 4096)
    block_size = [128, 128]
    n = (shape[0] // block_size[0]) * (shape[1] // block_size[1])
    x = tp.randn(*shape)
    scales = (tp.rand(n) * 0.2 + 0.01)
    zero_points = (tp.randn(n) * 5).to(tp.int32)
    x_npu = x.to("npu")
    scales_npu = scales.to("npu")
    zp_npu = zero_points.to("npu")

    npu_ms, _ = bench(tp.quantize_affine, x_npu, block_size, scales_npu, zp_npu,
                      tp.qint8, -128, 127)
    cpu_ms, _ = bench(tp.quantize_affine, x, block_size, scales, zero_points,
                      tp.qint8, -128, 127)
    report("quantize_affine(1024,4096,128)", npu_ms, cpu_ms)

    q = tp.quantize_affine(x, block_size, scales, zero_points, tp.qint8, -128, 127)
    q_npu = q.to("npu")
    npu_ms, _ = bench(tp.dequantize_affine, q_npu, block_size, scales_npu, zp_npu)
    cpu_ms, _ = bench(tp.dequantize_affine, q, block_size, scales, zero_points)
    report("dequantize_affine(1024,4096,128)", npu_ms, cpu_ms)

    npu_ms, _ = bench(tp.choose_scale_float8, x_npu, block_size,
                      tp.float8_e4m3fn, 0.1, 448.0)
    cpu_ms, _ = bench(tp.choose_scale_float8, x, block_size,
                      tp.float8_e4m3fn, 0.1, 448.0)
    report("choose_scale_float8(1024,4096,128)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()