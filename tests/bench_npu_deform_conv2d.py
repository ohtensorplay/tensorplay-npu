#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the deformable convolution.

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
    print(f"  {name:32s}  NPU {npu_ms:8.3f} ms  CPU {cpu_ms:8.3f} ms  "
          f"speedup {speedup:6.1f}x")


def main():
    tp.manual_seed(0)
    n, c, h, w = 8, 64, 32, 32
    oc, kh, kw = 64, 3, 3
    groups = 1
    stride = [1, 1]
    padding = [1, 1]
    dilation = [1, 1]
    oh = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1

    x = tp.randn(n, c, h, w).to(tp.float32)
    weight = tp.randn(oc, c // groups, kh, kw).to(tp.float32)
    bias = tp.randn(oc).to(tp.float32)
    offset = (tp.randn(n, 2 * groups * kh * kw, oh, ow) * 0.5).to(tp.float32)
    mask = tp.zeros((n, 1), dtype=tp.float32)

    xn, wn, bn, on, mn = (t.to("npu") for t in (x, weight, bias, offset, mask))

    def call_npu():
        return tp._C.deform_conv2d(xn, wn, on, mn, bn, stride, padding, dilation,
                                   groups, groups, False)

    def call_cpu():
        return tp._C.deform_conv2d(x, weight, offset, mask, bias, stride, padding,
                                   dilation, groups, groups, False)

    npu_ms, _ = bench(call_npu)
    cpu_ms, _ = bench(call_cpu)
    report(f"deform_conv2d {n}x{c}x{h}x{w} k{kh}x{kw}", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()