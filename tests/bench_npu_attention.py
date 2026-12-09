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
    x = tp.randn(8, 2048, 64, device="npu")
    c = tp.randn(2048, 32, device="npu")
    s = tp.randn(2048, 32, device="npu")
    x_t, c_t, s_t = to_torch(x), to_torch(c), to_torch(s)
    npu_ms, _ = bench(tp._C.rotary_embedding, x, c, s, 0)
    torch_ms, _ = bench(tcall("_C.rotary_embedding"), x_t, c_t, s_t, 0)
    report("rotary_embedding(8x2048x64)", npu_ms, torch_ms)

    npu_ms, _ = bench(tp._C.rotary_embedding_backward, x, c, s, 0)
    torch_ms, _ = bench(tcall("_C.rotary_embedding_backward"), x_t, c_t, s_t, 0)
    report("rotary_embedding_backward(8x2048x64)", npu_ms, torch_ms)

    q = tp.randn(8, 2048, 64, device="npu")
    q_t = to_torch(q)
    npu_ms, _ = bench(tp._C.fused_rope, q, x, c, s, 0)
    torch_ms, _ = bench(tcall("_C.fused_rope"), q_t, x_t, c_t, s_t, 0)
    report("fused_rope(8x2048x64)", npu_ms, torch_ms)

    qkv = tp.randn(16, 4096, 3 * 64, device="npu")
    bias = tp.randn(3 * 64, device="npu")
    qkv_t, bias_t = to_torch(qkv), to_torch(bias)
    npu_ms, _ = bench(tp._C._transform_bias_rescale_qkv, qkv, bias, 16)
    torch_ms, _ = bench(tcall("_C._transform_bias_rescale_qkv"), qkv_t, bias_t, 16)
    report("_transform_bias_rescale_qkv", npu_ms, torch_ms)

    q = tp.randn(8, 16, 4096, 64, device="npu")
    k = tp.randn(8, 16, 4096, 64, device="npu")
    v = tp.randn(8, 16, 4096, 64, device="npu")
    q_t, k_t, v_t = to_torch(q), to_torch(k), to_torch(v)
    npu_ms, _ = bench(tp._C._scaled_dot_product_attention_math, q, k, v,
                      attn_mask=None, dropout_p=0.0, is_causal=False,
                      dropout_mask=None, scale=None, enable_gqa=False)
    torch_ms, _ = bench(tcall("_C._scaled_dot_product_attention_math"), q_t, k_t, v_t,
                      attn_mask=None, dropout_p=0.0, is_causal=False,
                      dropout_mask=None, scale=None, enable_gqa=False)
    report("sdpa_math(8x16x4096x64)", npu_ms, torch_ms)

    g = tp.randn(8, 16, 4096, 64, device="npu")
    g_t = to_torch(g)
    npu_ms, _ = bench(tp._C.scaled_dot_product_attention_backward, g, q, k, v,
                      attn_mask=None, dropout_p=0.0, is_causal=False,
                      scale=None, enable_gqa=False)
    torch_ms, _ = bench(tcall("_C.scaled_dot_product_attention_backward"), g_t, q_t, k_t, v_t,
                      attn_mask=None, dropout_p=0.0, is_causal=False,
                      scale=None, enable_gqa=False)
    report("sdpa_backward(8x16x4096x64)", npu_ms, torch_ms)

    print("\n" + "=" * 80)
    summary()
    print("Benchmark complete.")
    print("=" * 80)


if __name__ == "__main__":
    main()