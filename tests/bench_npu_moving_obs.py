#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the fused moving-average observer.

The observer run is measured against the standalone pseudo-quantization launch
so the cost of the range reduction and the parameter derivation shows up next
to it.

Run on the remote dev env with CANN sourced.
"""

import statistics
import time

import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()

INF = float("inf")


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


def state(channels, dev):
    running_min = tp.full((channels,), INF, dtype=tp.float32)
    running_max = tp.full((channels,), -INF, dtype=tp.float32)
    scale = tp.zeros((channels,), dtype=tp.float32)
    zero_point = tp.zeros((channels,), dtype=tp.int64)
    if dev:
        running_min = running_min.to("npu")
        running_max = running_max.to("npu")
        scale = scale.to("npu")
        zero_point = zero_point.to("npu")
    return [running_min, running_max, scale, zero_point]


def observer(x, dev, per_row, ch_axis):
    channels = x.size(ch_axis) if per_row else 1
    st = state(channels, dev)
    on = tp.tensor([1], dtype=tp.int32)
    fq = tp.tensor([1], dtype=tp.int32)
    if dev:
        on = on.to("npu")
        fq = fq.to("npu")
    return lambda: tp.fused_moving_avg_obs_fake_quant(
        x, on, fq, *st, 0.01, -128, 127, ch_axis, per_row, False)


def main():
    tp.manual_seed(0)
    x = tp.randn(2048, 2048).to(tp.float32)
    xn = x.to("npu")

    cpu_ms = bench(observer(x, False, False, 0))
    npu_ms = bench(observer(xn, True, False, 0))
    report("observer per tensor (2048^2)", npu_ms, cpu_ms)

    cpu_ms = bench(observer(x, False, True, 1))
    npu_ms = bench(observer(xn, True, True, 1))
    report("observer per channel (2048^2)", npu_ms, cpu_ms)

    cpu_ms = bench(lambda: tp.fake_quantize_per_tensor_affine(x, 0.05, 3, -128, 127))
    npu_ms = bench(lambda: tp.fake_quantize_per_tensor_affine(xn, 0.05, 3, -128, 127))
    report("fake_quant per tensor (2048^2)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()
