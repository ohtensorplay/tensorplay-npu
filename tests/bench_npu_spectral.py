#!/usr/bin/env python3
"""Performance benchmark: NPU vs CPU for the spectral transforms.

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
    x = tp.randn(64, 4096).to(tp.float32)
    xn = x.to("npu")
    cpu_ms = bench(lambda t: tp.fft_rfft(t, -1, -1, "backward"), x)
    npu_ms = bench(lambda t: tp.fft_rfft(t, -1, -1, "backward"), xn)
    report("fft_rfft (64 x 4096)", npu_ms, cpu_ms)

    window = tp.hann_window(512).to(tp.float32)
    w = window.to("npu")
    cpu_ms = bench(lambda t, u: tp.stft(t, 512, 128, 512, u, True, "reflect", False, True, True),
                   x, window)
    npu_ms = bench(lambda t, u: tp.stft(t, 512, 128, 512, u, True, "reflect", False, True, True),
                   xn, w)
    report("stft (64 x 4096, n=512)", npu_ms, cpu_ms)

    spec = tp.stft(x, 512, 128, 512, window, True, "reflect", False, True, True)
    specn = spec.to("npu")
    cpu_ms = bench(lambda s, u: tp.istft(s, 512, 128, 512, u, True, False, True, None, False),
                   spec, window)
    npu_ms = bench(lambda s, u: tp.istft(s, 512, 128, 512, u, True, False, True, None, False),
                   specn, w)
    report("istft (64 x 4096, n=512)", npu_ms, cpu_ms)

    grad = tp.complex(tp.randn(*tuple(spec.shape)), tp.randn(*tuple(spec.shape)))
    gradn = grad.to("npu")
    cpu_ms = bench(lambda g, t, u: tp.stft_backward(g, t, 512, 128, 512, u, True,
                                                    "reflect", False, True),
                   grad, x, window)
    npu_ms = bench(lambda g, t, u: tp.stft_backward(g, t, 512, 128, 512, u, True,
                                                    "reflect", False, True),
                   gradn, xn, w)
    report("stft_backward (64 x 4096, n=512)", npu_ms, cpu_ms)

    z = tp.complex(x, x)
    zn = z.to("npu")
    cpu_ms = bench(lambda t: tp.fft_fft(t, -1, -1, "backward"), z)
    npu_ms = bench(lambda t: tp.fft_fft(t, -1, -1, "backward"), zn)
    report("fft_fft (64 x 4096)", npu_ms, cpu_ms)

    grad = tp.complex(tp.randn(64, 4096), tp.randn(64, 4096))
    gradn = grad.to("npu")
    cpu_ms = bench(lambda g: tp.fft_fft_backward(g, z, -1, "backward"), grad)
    npu_ms = bench(lambda g: tp.fft_fft_backward(g, zn, -1, "backward"), gradn)
    report("fft_fft_backward (64 x 4096)", npu_ms, cpu_ms)

    cpu_ms = bench(lambda g: tp.fft_rfft_backward(g, x, -1, "backward"), grad)
    npu_ms = bench(lambda g: tp.fft_rfft_backward(g, xn, -1, "backward"), gradn)
    report("fft_rfft_backward (64 x 4096)", npu_ms, cpu_ms)

    grid = tp.randn(64, 128).to(tp.float32)
    gn = grid.to("npu")
    cpu_ms = bench(lambda t: tp.fft_rfft2(t, None, [-2, -1], "backward"), grid)
    npu_ms = bench(lambda t: tp.fft_rfft2(t, None, [-2, -1], "backward"), gn)
    report("fft_rfft2 (64 x 128)", npu_ms, cpu_ms)

    print("\n" + "=" * 80)
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()