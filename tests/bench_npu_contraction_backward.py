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
    mm_a = tp.randn(1024, 1024, device="npu")
    mm_b = tp.randn(1024, 1024, device="npu")
    mm_g = tp.matmul(mm_a, mm_b)
    mm_a_t, mm_b_t, mm_g_t = to_torch(mm_a), to_torch(mm_b), to_torch(mm_g)
    npu_ms, _ = bench(tp.matmul_backward_self, mm_g, mm_a, mm_b)
    torch_ms, _ = bench(tcall("matmul_backward_self"), mm_g_t, mm_a_t, mm_b_t)
    report("matmul_backward_self(1K)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp.inner_backward_self, mm_g, mm_a, mm_b)
    torch_ms, _ = bench(tcall("inner_backward_self"), mm_g_t, mm_a_t, mm_b_t)
    report("inner_backward_self(1K)", npu_ms, torch_ms)

    x = tp.randn(8, 16, 32, 64, device="npu")
    g = tp.randn(32, 8, 64, 16, device="npu")
    g_t, x_t = to_torch(g), to_torch(x)
    npu_ms, _ = bench(tp.permute_backward, g, x, [2, 0, 3, 1])
    torch_ms, _ = bench(tcall("permute_backward"), g_t, x_t, [2, 0, 3, 1])
    report("permute_backward(8x16x32x64)", npu_ms, torch_ms)

    lists = [tp.randn(1024, 1024, device="npu") for _ in range(4)]
    lists_t = [to_torch(t) for t in lists]
    npu_ms, _ = bench(tp._foreach_pow, 2.0, lists)
    torch_ms, _ = bench(tcall("_foreach_pow"), 2.0, lists_t)
    report("_foreach_pow.ScalarAndTensor(4M)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._foreach_clone, lists)
    torch_ms, _ = bench(tcall("_foreach_clone"), lists_t)
    report("_foreach_clone(4M)", npu_ms, torch_ms)

    gg = tp.randn(4096, 1024, device="npu")
    grad = tp.randn(4096, 1024, device="npu")
    mask = tp.rand(4096, 1024, device="npu") > 0.0
    gg_t, grad_t, mask_t = to_torch(gg), to_torch(grad), to_torch(mask)
    npu_ms, _ = bench(tp.native_dropout_double_backward, gg, grad, mask, 2.0)
    torch_ms, _ = bench(tcall("native_dropout_double_backward"), gg_t, grad_t, mask_t, 2.0)
    report("native_dropout_double_backward", npu_ms, torch_ms)

    print("\n" + "=" * 80)
    summary()
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()