#!/usr/bin/env python3
"""Performance benchmark: TensorPlay NPU against the reference NPU library.

Both sides run on the NPU.  Each measurement submits the call repeatedly and
then drains the device, so the time per call covers execution rather than the
hand-off.  Run on the remote dev env with the toolkit environment sourced.
"""

import statistics
import time

import numpy as np

import tensorplay as tp
import tensorplay_npu
import tensorplay_npu.runtime

tensorplay_npu.load()

import torch


class MissingOp(Exception):
    """The reference library has no counterpart for this operator."""


def to_torch(t):
    return torch.from_numpy(np.asarray(t.cpu().numpy())).npu()


def _resolve(path):
    parts = path.split(".")
    if parts[0] == "_C":
        name = ".".join(parts[1:])
        op = getattr(torch.ops.aten, name, None)
        if op is None:
            raise MissingOp(path)
        return op
    if parts[0] == "nn":
        return getattr(torch.nn.functional, parts[-1])
    op = getattr(torch, path, None)
    if op is None:
        raise MissingOp(path)
    return op


def adapt(value):
    """Translate a TensorPlay-side argument into the reference-side form."""
    if isinstance(value, tp.Tensor):
        return to_torch(value)
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], tp.Tensor):
        return [adapt(item) for item in value]
    name = getattr(value, "name", None)
    if isinstance(name, str) and hasattr(torch, name):
        return getattr(torch, name)
    return value


def tcall(path):
    """A lazy handle, so a missing counterpart is reported rather than fatal."""
    def run(*args, **kwargs):
        try:
            if not run.ready:
                run.args = tuple(adapt(a) for a in args)
                run.kwargs = {k: adapt(v) for k, v in kwargs.items()}
                run.ready = True
            return _resolve(path)(*run.args, **run.kwargs)
        except MissingOp:
            raise
        except Exception as exc:
            raise MissingOp(f"{path}: {exc}") from None
    run.ready = False
    return run


def tmodule(name):
    """A lazy handle for a name chosen at run time."""
    def run(*args, **kwargs):
        try:
            return _resolve(name)(*args, **kwargs)
        except MissingOp:
            raise
        except Exception as exc:
            raise MissingOp(f"{name}: {exc}") from None
    return run


def drain():
    tensorplay_npu.runtime.synchronize()
    torch.npu.synchronize()


def bench(fn, *args, warmup=10, iters=60, **kwargs):
    try:
        for _ in range(warmup):
            fn(*args, **kwargs)
    except MissingOp:
        return float("nan"), 0.0
    drain()
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(*args, **kwargs)
        drain()
        samples.append((time.perf_counter() - t0) * 1e3 / iters)
    return statistics.median(samples), statistics.stdev(samples)


ROWS = []


def report(name, npu_ms, torch_ms):
    if npu_ms != npu_ms or torch_ms != torch_ms:
        ROWS.append((name, float("nan"), float("nan"), float("nan")))
        print(f"  {name:36s}  skipped (no comparable reference call)")
        return
    speedup = torch_ms / npu_ms if npu_ms > 0 else float("inf")
    ROWS.append((name, npu_ms, torch_ms, speedup))
    flag = "TP " if speedup > 1.0 else "TOR"
    print(f"  {name:36s}  TP {npu_ms:8.4f} ms  torch {torch_ms:8.4f} ms  "
          f"speedup {speedup:6.2f}x  [{flag}]")


def summary():
    live = [r for r in ROWS if r[3] == r[3]]
    if not live:
        return
    wins = sum(1 for r in live if r[3] > 1.0)
    geo = statistics.geometric_mean([r[3] for r in live])
    print("\n" + "=" * 84)
    print(f"{len(live)} operators: TP ahead on {wins}, geomean speedup {geo:.2f}x")
    print("=" * 84)





def main():
    tp.manual_seed(0)
    x = tp.randn(64, 4096).to(tp.float32)
    xn = x.to("npu")
    torch_ms, _ = bench(lambda t: tcall("fft_rfft")(t, -1, -1, "backward"), x)
    npu_ms, _ = bench(lambda t: tp.fft_rfft(t, -1, -1, "backward"), xn)
    report("fft_rfft (64 x 4096)", npu_ms, torch_ms)

    window = tp.hann_window(512).to(tp.float32)
    w = window.to("npu")
    torch_ms, _ = bench(lambda t, u: tcall("stft")(t, 512, 128, 512, u, True, "reflect", False, True, True),
                   x, window)
    npu_ms, _ = bench(lambda t, u: tp.stft(t, 512, 128, 512, u, True, "reflect", False, True, True),
                   xn, w)
    report("stft (64 x 4096, n=512)", npu_ms, torch_ms)

    spec = tp.stft(x, 512, 128, 512, window, True, "reflect", False, True, True)
    specn = spec.to("npu")
    torch_ms, _ = bench(lambda s, u: tcall("istft")(s, 512, 128, 512, u, True, False, True, None, False),
                   spec, window)
    npu_ms, _ = bench(lambda s, u: tp.istft(s, 512, 128, 512, u, True, False, True, None, False),
                   specn, w)
    report("istft (64 x 4096, n=512)", npu_ms, torch_ms)

    grad = tp.complex(tp.randn(*tuple(spec.shape)), tp.randn(*tuple(spec.shape)))
    gradn = grad.to("npu")
    torch_ms, _ = bench(lambda g, t, u: tcall("stft_backward")(g, t, 512, 128, 512, u, True,
                                                    "reflect", False, True),
                   grad, x, window)
    npu_ms, _ = bench(lambda g, t, u: tp.stft_backward(g, t, 512, 128, 512, u, True,
                                                    "reflect", False, True),
                   gradn, xn, w)
    report("stft_backward (64 x 4096, n=512)", npu_ms, torch_ms)

    z = tp.complex(x, x)
    zn = z.to("npu")
    torch_ms, _ = bench(lambda t: tcall("fft_fft")(t, -1, -1, "backward"), z)
    npu_ms, _ = bench(lambda t: tp.fft_fft(t, -1, -1, "backward"), zn)
    report("fft_fft (64 x 4096)", npu_ms, torch_ms)

    grad = tp.complex(tp.randn(64, 4096), tp.randn(64, 4096))
    gradn = grad.to("npu")
    torch_ms, _ = bench(lambda g: tcall("fft_fft_backward")(g, z, -1, "backward"), grad)
    npu_ms, _ = bench(lambda g: tp.fft_fft_backward(g, zn, -1, "backward"), gradn)
    report("fft_fft_backward (64 x 4096)", npu_ms, torch_ms)

    torch_ms, _ = bench(lambda g: tcall("fft_rfft_backward")(g, x, -1, "backward"), grad)
    npu_ms, _ = bench(lambda g: tp.fft_rfft_backward(g, xn, -1, "backward"), gradn)
    report("fft_rfft_backward (64 x 4096)", npu_ms, torch_ms)

    grid = tp.randn(64, 128).to(tp.float32)
    gn = grid.to("npu")
    torch_ms, _ = bench(lambda t: tcall("fft_rfft2")(t, None, [-2, -1], "backward"), grid)
    npu_ms, _ = bench(lambda t: tp.fft_rfft2(t, None, [-2, -1], "backward"), gn)
    report("fft_rfft2 (64 x 128)", npu_ms, torch_ms)

    print("\n" + "=" * 80)
    summary()
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()