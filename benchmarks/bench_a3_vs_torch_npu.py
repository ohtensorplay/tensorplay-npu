#!/usr/bin/env python3
"""Head-to-head Ascend A3 benchmark: ``tensorplay-npu`` vs ``torch_npu``.

Each framework runs in its own isolated subprocess, and each workload builds
its own inputs lazily and releases them before the next workload so allocators,
caches, and compiler runtimes never interfere across cases.

Covers:
  1. Eager dispatch latency (1000x small add)
  2. Elementwise (4096^2 add/relu/gelu/silu, fp32 & bf16)
  3. Matmul (1024/4096 fp16/bf16/fp32, BMM bf16)
  4. LLM primitives (RMSNorm, AddRMSNorm, RoPE NeoX, SwiGLU, bf16)
  5. FlashAttention / SDPA (fwd, fwd+bwd, GQA causal, decode GQA FIA V5, bf16)
  6. MLP forward & training step (fp16 & fp32)
  7. Transformer layer forward+backward (bf16)
  8. ACLGraph vs NPUGraph replay (3x MLP block + 50-op chain, bf16)
  9. Compiler (tp.compile backend="npu" vs torch.compile / NPUGraph)
 10. Memory transfers (H2D, D2H, intra D2D, P2P D2D npu:0 -> npu:1, 64 MiB)
 11. 2-chip HCCL AllReduce (64 MiB bf16)

Usage:
    python benchmarks/bench_a3_vs_torch_npu.py
    python benchmarks/bench_a3_vs_torch_npu.py -k "matmul" --iters 30
    python benchmarks/bench_a3_vs_torch_npu.py --md results.md --json results.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from typing import Any, Callable


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _Framework:
    def __init__(self, side: str) -> None:
        self.side = side
        if side == "torch":
            import torch
            import torch_npu  # noqa: F401

            self.m = torch
            self.npu = torch.npu
            self.nn = torch.nn
            self.F = torch.nn.functional
            self.optim = torch.optim
            self.sync = torch.npu.synchronize
        else:
            import tensorplay as tp

            import tensorplay_npu

            tensorplay_npu.load()
            self.m = tp
            self.npu = tp.npu
            self.nn = tp.nn
            self.F = tp.nn.functional
            self.optim = tp.optim
            self.sync = tp.npu.synchronize

    def dtype(self, name: str):
        return {
            "fp32": self.m.float32,
            "fp16": self.m.float16,
            "bf16": self.m.bfloat16,
        }[name]

    def randn(self, *shape: int, dtype: str = "fp32", device: str = "npu:0"):
        return self.m.randn(*shape, dtype=self.dtype(dtype), device=device)


def _measure_ms(
    sync: Callable[[], None],
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iters: int = 30,
    repeats: int = 5,
    batch: int = 1,
) -> float:
    """Return median per-call latency in milliseconds."""
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        sync()
        samples.append((time.perf_counter() - t0) * 1e3 / (iters * batch))
    return statistics.median(samples)


# Each entry is (category, label, setup_fn(fx) -> callable, timing_kwargs)
CaseSpec = tuple[str, str, Callable[[_Framework], Callable[[], Any]], dict[str, int]]


def _case_specs(fx: _Framework) -> list[CaseSpec]:
    specs: list[CaseSpec] = []

    # 1. Eager dispatch latency (1000x small add)
    def setup_eager(f: _Framework):
        s = f.randn(16, 16, dtype="fp32")

        def run():
            for _ in range(1000):
                _ = s + s

        return run

    specs.append((
        "Eager Dispatch",
        "eager dispatch 1000x add 16x16 fp32 (ms/1000)",
        setup_eager,
        {"warmup": 3, "iters": 1, "repeats": 5},
    ))

    # 2. Elementwise (4096^2)
    for dt in ("fp32", "bf16"):
        def _make_add(d=dt):
            def setup(f: _Framework):
                x, y = f.randn(4096, 4096, dtype=d), f.randn(4096, 4096, dtype=d)
                return lambda: x + y

            return setup

        def _make_unary(op_name: str, d=dt):
            def setup(f: _Framework):
                x = f.randn(4096, 4096, dtype=d)
                op = getattr(f.F, op_name)
                return lambda: op(x)

            return setup

        specs.append(("Elementwise", f"add 4096^2 {dt}", _make_add(), {}))
        for op_name in ("relu", "gelu", "silu"):
            specs.append(("Elementwise", f"{op_name} 4096^2 {dt}", _make_unary(op_name), {}))

    # 3. Matmul (fp16 / bf16 / fp32) + BMM
    for dt in ("fp16", "bf16", "fp32"):
        for n in (1024, 4096):
            def _make_mm(sz=n, d=dt):
                def setup(f: _Framework):
                    a, b = f.randn(sz, sz, dtype=d), f.randn(sz, sz, dtype=d)
                    return lambda: f.m.mm(a, b)

                return setup

            kw = {"warmup": 20, "iters": 100} if n <= 1024 else {}
            specs.append(("Matmul", f"mm {n}x{n} {dt}", _make_mm(), kw))

    def setup_bmm(f: _Framework):
        a = f.randn(32, 512, 64, dtype="bf16")
        b = f.randn(32, 64, 512, dtype="bf16")
        return lambda: f.m.bmm(a, b)

    specs.append(("Matmul", "bmm 32x512x64x512 bf16", setup_bmm, {"warmup": 20, "iters": 100}))

    # 4. LLM Primitives (bf16): RMSNorm, AddRMSNorm, RoPE NeoX, SwiGLU
    def setup_rmsnorm(f: _Framework):
        x = f.randn(4096, 4096, dtype="bf16")
        w = f.randn(4096, dtype="bf16")
        return lambda: f.F.rms_norm(x, (4096,), w, 1e-6)

    specs.append(("LLM Kernels", "rmsnorm 4096x4096 bf16", setup_rmsnorm, {}))

    def setup_add_rmsnorm(f: _Framework):
        x = f.randn(4096, 4096, dtype="bf16")
        r = f.randn(4096, 4096, dtype="bf16")
        w = f.randn(4096, dtype="bf16")
        if f.side == "torch":
            import torch_npu

            if hasattr(torch_npu, "npu_add_rms_norm"):
                return lambda: torch_npu.npu_add_rms_norm(x, r, w, 1e-6)[0]
            return lambda: f.F.rms_norm(x + r, (4096,), w, 1e-6)
        npu_ops = getattr(getattr(f.m, "ops", None), "npu", None)
        if npu_ops is not None and hasattr(npu_ops, "add_rms_norm"):
            return lambda: npu_ops.add_rms_norm(x, r, w, 1e-6)[0]
        return lambda: f.F.rms_norm(x + r, (4096,), w, 1e-6)

    specs.append(("LLM Kernels", "add_rmsnorm 4096x4096 bf16", setup_add_rmsnorm, {}))

    def setup_rope(f: _Framework):
        if f.side == "torch":
            import torch_npu

            q = f.randn(2, 2048, 32, 128, dtype="bf16")
            c = f.randn(1, 2048, 1, 128, dtype="bf16")
            s = f.randn(1, 2048, 1, 128, dtype="bf16")
            return lambda: torch_npu.npu_rotary_mul(q, c, s)
        # _fused_rope_neox: input [B, H, S, D], cos/sin [B, S, D/2]
        q = f.randn(2, 32, 2048, 128, dtype="bf16")
        c = f.randn(2, 2048, 64, dtype="bf16")
        s = f.randn(2, 2048, 64, dtype="bf16")
        return lambda: f.m._C._fused_rope_neox(q, c, s)

    specs.append(("LLM Kernels", "rope neox B2 S2048 H32 D128 bf16", setup_rope, {}))

    def setup_swiglu(f: _Framework):
        packed = f.randn(4096, 22016, dtype="bf16")
        if f.side == "torch":
            import torch_npu

            return lambda: torch_npu.npu_swiglu(packed, dim=-1)
        return lambda: f.m._C.silu_and_mul(packed)

    specs.append(("LLM Kernels", "swiglu 4096x11008 bf16", setup_swiglu, {}))

    # 5. FlashAttention / SDPA (bf16)
    def setup_sdpa_fwd(f: _Framework):
        q = f.randn(4, 32, 1024, 128, dtype="bf16")
        k = f.randn(4, 32, 1024, 128, dtype="bf16")
        v = f.randn(4, 32, 1024, 128, dtype="bf16")
        return lambda: f.F.scaled_dot_product_attention(q, k, v, is_causal=True)

    specs.append((
        "FlashAttention",
        "sdpa fwd B4 H32 S1024 D128 causal bf16",
        setup_sdpa_fwd,
        {"warmup": 5, "iters": 15},
    ))

    def setup_sdpa_fwd_bwd(f: _Framework):
        q = f.randn(4, 32, 1024, 128, dtype="bf16").requires_grad_(True)
        k = f.randn(4, 32, 1024, 128, dtype="bf16").requires_grad_(True)
        v = f.randn(4, 32, 1024, 128, dtype="bf16").requires_grad_(True)
        dy = f.randn(4, 32, 1024, 128, dtype="bf16")

        def run():
            q.grad = None
            k.grad = None
            v.grad = None
            out = f.F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out.backward(dy)
            return out

        return run

    specs.append((
        "FlashAttention",
        "sdpa fwd+bwd B4 H32 S1024 D128 causal bf16",
        setup_sdpa_fwd_bwd,
        {"warmup": 5, "iters": 15},
    ))

    def setup_sdpa_gqa(f: _Framework):
        q = f.randn(4, 32, 1024, 128, dtype="bf16")
        k = f.randn(4, 8, 1024, 128, dtype="bf16")
        v = f.randn(4, 8, 1024, 128, dtype="bf16")
        return lambda: f.F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    specs.append((
        "FlashAttention",
        "sdpa gqa fwd B4 Hq32 Hkv8 S1024 D128 causal bf16",
        setup_sdpa_gqa,
        {"warmup": 5, "iters": 15},
    ))

    def setup_sdpa_decode(f: _Framework):
        q = f.randn(4, 32, 1, 128, dtype="bf16")
        k = f.randn(4, 8, 2048, 128, dtype="bf16")
        v = f.randn(4, 8, 2048, 128, dtype="bf16")
        return lambda: f.F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)

    specs.append((
        "FlashAttention",
        "sdpa decode GQA B4 Hq32 Hkv8 S2048 D128 bf16",
        setup_sdpa_decode,
        {"warmup": 5, "iters": 20},
    ))

    # 6. MLP forward & train step (fp16 & fp32)
    for dt in ("fp16", "fp32"):
        def _make_mlp_fwd(d=dt):
            def setup(f: _Framework):
                mlp = f.nn.Sequential(
                    f.nn.Linear(1024, 4096), f.nn.GELU(), f.nn.Linear(4096, 1024)
                ).to("npu:0").to(f.dtype(d))
                x = f.randn(256, 1024, dtype=d)
                return lambda: mlp(x)

            return setup

        def _make_mlp_step(d=dt):
            def setup(f: _Framework):
                mlp = f.nn.Sequential(
                    f.nn.Linear(1024, 4096), f.nn.GELU(), f.nn.Linear(4096, 1024)
                ).to("npu:0").to(f.dtype(d))
                opt = f.optim.SGD(mlp.parameters(), lr=1e-3)
                x = f.randn(256, 1024, dtype=d)
                t = f.randn(256, 1024, dtype=d)

                def step():
                    opt.zero_grad()
                    loss = ((mlp(x) - t) ** 2).mean()
                    loss.backward()
                    opt.step()
                    return loss

                return step

            return setup

        specs.append(("MLP", f"mlp fwd b256 1024-4096 {dt}", _make_mlp_fwd(), {}))
        specs.append(("MLP", f"mlp train step b256 1024-4096 {dt}", _make_mlp_step(), {}))

    # 7. Transformer Layer fwd+bwd (bf16: B=4, S=512, D=2048, H=16, FFN=5632)
    def setup_transformer(f: _Framework):
        B_t, S_t, D_t, H_t, FFN_t = 4, 512, 2048, 16, 5632
        head_d = D_t // H_t
        wq = (f.randn(D_t, D_t, dtype="bf16") * 0.02).detach().requires_grad_(True)
        wk = (f.randn(D_t, D_t, dtype="bf16") * 0.02).detach().requires_grad_(True)
        wv = (f.randn(D_t, D_t, dtype="bf16") * 0.02).detach().requires_grad_(True)
        wo = (f.randn(D_t, D_t, dtype="bf16") * 0.02).detach().requires_grad_(True)
        w1 = (f.randn(D_t, FFN_t, dtype="bf16") * 0.02).detach().requires_grad_(True)
        w2 = (f.randn(D_t, FFN_t, dtype="bf16") * 0.02).detach().requires_grad_(True)
        w3 = (f.randn(FFN_t, D_t, dtype="bf16") * 0.02).detach().requires_grad_(True)
        ln1 = f.randn(D_t, dtype="bf16").detach().requires_grad_(True)
        ln2 = f.randn(D_t, dtype="bf16").detach().requires_grad_(True)
        params = [wq, wk, wv, wo, w1, w2, w3, ln1, ln2]
        tx = f.randn(B_t, S_t, D_t, dtype="bf16")
        tdy = f.randn(B_t, S_t, D_t, dtype="bf16")

        def run():
            for p in params:
                p.grad = None
            h = f.F.rms_norm(tx, (D_t,), ln1, 1e-6)
            q = (h @ wq).view(B_t, S_t, H_t, head_d).transpose(1, 2)
            k = (h @ wk).view(B_t, S_t, H_t, head_d).transpose(1, 2)
            v = (h @ wv).view(B_t, S_t, H_t, head_d).transpose(1, 2)
            attn = f.F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(B_t, S_t, D_t)
            h2 = tx + (attn @ wo)
            n2 = f.F.rms_norm(h2, (D_t,), ln2, 1e-6)
            ffn = (f.F.silu(n2 @ w1) * (n2 @ w2)) @ w3
            out = h2 + ffn
            out.backward(tdy)
            return out

        return run

    specs.append((
        "Transformer",
        "transformer layer fwd+bwd B4 S512 D2048 bf16",
        setup_transformer,
        {"warmup": 5, "iters": 15},
    ))

    # 8. ACLGraph vs NPUGraph replay (3x MLP block + 50-op pointwise chain, bf16)
    def setup_graph_mlp(f: _Framework):
        gx = f.randn(64, 512, dtype="bf16")
        gw1 = f.randn(512, 1024, dtype="bf16") * 0.05
        gw2 = f.randn(1024, 512, dtype="bf16") * 0.05

        def body():
            h = gx
            for _ in range(3):
                h = (f.F.silu(h @ gw1) @ gw2) + h
            return h

        s = f.npu.Stream()
        with f.npu.stream(s):
            for _ in range(3):
                _ = body()
        s.synchronize()
        g = f.npu.NPUGraph()
        with f.npu.graph(g, stream=s):
            _out = body()
        return lambda: (g.replay(), _out)[0]

    specs.append((
        "ACLGraph",
        "graph replay 3x MLP block 64x512 bf16",
        setup_graph_mlp,
        {"warmup": 20, "iters": 100},
    ))

    def setup_graph_chain50(f: _Framework):
        x = f.randn(256, 256, dtype="bf16")

        def body():
            h = x
            for _ in range(25):
                h = f.F.relu(h + 0.01)
            return h

        s = f.npu.Stream()
        with f.npu.stream(s):
            for _ in range(3):
                _ = body()
        s.synchronize()
        g = f.npu.NPUGraph()
        with f.npu.graph(g, stream=s):
            _out = body()
        return lambda: (g.replay(), _out)[0]

    specs.append((
        "ACLGraph",
        "graph replay chain50 256x256 bf16",
        setup_graph_chain50,
        {"warmup": 20, "iters": 100},
    ))

    # 9. Compiler: tp.compile(backend="npu", mode="reduce-overhead") vs torch.compile / NPUGraph
    def setup_compile_mlp(f: _Framework):
        cx = f.randn(256, 1024, dtype="bf16")
        cw1 = f.randn(1024, 2048, dtype="bf16") * 0.05
        cw2 = f.randn(2048, 1024, dtype="bf16") * 0.05

        def workload(x, a, b):
            return (f.F.relu(x @ a) @ b) + x

        if f.side == "tp":
            fn = f.m.compile(workload, backend="npu", mode="reduce-overhead")
        else:
            try:
                fn = f.m.compile(workload, backend="inductor", mode="reduce-overhead")
                _ = fn(cx, cw1, cw2)
                f.sync()
            except Exception:
                fn = workload
        return lambda: fn(cx, cw1, cw2)

    specs.append((
        "Compiler",
        "compile mlp block 256x1024 bf16",
        setup_compile_mlp,
        {"warmup": 10, "iters": 50},
    ))

    def setup_compile_chain50(f: _Framework):
        x = f.randn(256, 256, dtype="bf16")

        def workload(a):
            h = a
            for _ in range(25):
                h = f.F.relu(h + 0.01)
            return h

        if f.side == "tp":
            fn = f.m.compile(workload, backend="npu", mode="reduce-overhead")
        else:
            try:
                fn = f.m.compile(workload, backend="inductor", mode="reduce-overhead")
                _ = fn(x)
                f.sync()
            except Exception:
                fn = workload
        return lambda: fn(x)

    specs.append((
        "Compiler",
        "compile chain50 256x256 bf16 (Stax+ACLGraph)",
        setup_compile_chain50,
        {"warmup": 10, "iters": 50},
    ))

    # 10. Memory transfers: H2D, D2H, intra D2D, P2P D2D (64 MiB)
    def setup_h2d(f: _Framework):
        host = f.m.randn(4096, 4096, dtype=f.m.float32)
        return lambda: host.to("npu:0")

    def setup_d2h(f: _Framework):
        dev = f.randn(4096, 4096, dtype="fp32")
        return lambda: dev.cpu()

    def setup_d2d_intra(f: _Framework):
        src = f.randn(4096, 4096, dtype="fp32")
        dst = f.m.empty(4096, 4096, dtype=f.m.float32, device="npu:0")
        return lambda: dst.copy_(src)

    specs.append(("Memory", "h2d 64MiB fp32", setup_h2d, {}))
    specs.append(("Memory", "d2h 64MiB fp32", setup_d2h, {}))
    specs.append(("Memory", "d2d intra npu:0 64MiB fp32", setup_d2d_intra, {}))

    if fx.npu.device_count() >= 2:
        def setup_p2p(f: _Framework):
            src = f.randn(4096, 4096, dtype="fp32", device="npu:0")
            dst = f.m.empty(4096, 4096, dtype=f.m.float32, device="npu:1")
            return lambda: dst.copy_(src)

        specs.append(("Memory", "p2p d2d npu:0->npu:1 64MiB fp32", setup_p2p, {}))

    return specs


def _bench_hccl_2chip(side: str, warmup: int, iters: int) -> float | str:
    """Measure 2-chip HCCL AllReduce (64 MiB bf16) in 2 isolated worker processes."""
    port = _free_port()
    worker = f"""
import json, os, statistics, time
side = {side!r}
if side == "torch":
    import torch as m
    import torch_npu
    import torch.distributed as dist
    rank = int(os.environ["RANK"])
    m.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=2)
    sync = lambda: m.npu.synchronize(rank)
else:
    import tensorplay as m
    import tensorplay.distributed as dist
    import tensorplay_npu
    tensorplay_npu.load()
    rank = int(os.environ["RANK"])
    m.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=2)
    sync = lambda: m.npu.synchronize(rank)

try:
    t = m.randn(32 * 1024 * 1024, dtype=m.bfloat16, device=f"npu:{{rank}}")  # 64 MiB
    for _ in range({warmup}):
        dist.all_reduce(t)
    sync()
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range({iters}):
            dist.all_reduce(t)
        sync()
        samples.append((time.perf_counter() - t0) * 1e3 / {iters})
    if rank == 0:
        print(json.dumps({{"ms": statistics.median(samples)}}))
finally:
    dist.destroy_process_group()
"""
    procs = []
    for rank in (0, 1):
        env = os.environ.copy()
        env.update({
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "RANK": str(rank),
            "WORLD_SIZE": "2",
            "LOCAL_RANK": str(rank),
        })
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", worker],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    outs = [p.communicate(timeout=120) for p in procs]
    if any(p.returncode != 0 for p in procs):
        err_msg = " | ".join(
            f"r{i}:{(e or o).strip().splitlines()[-1] if (e or o).strip() else p.returncode}"
            for i, (p, (o, e)) in enumerate(zip(procs, outs))
            if p.returncode != 0
        )
        return f"error: {err_msg[:180]}"
    json_lines = [line for line in outs[0][0].splitlines() if line.startswith("{")]
    if not json_lines:
        return "error: no rank-0 output"
    return float(json.loads(json_lines[-1])["ms"])


def _run_side(side: str, filter_text: str | None, iters: int, skip_hccl: bool) -> dict[str, Any]:
    fx = _Framework(side)
    results: dict[str, Any] = {}
    meta = {
        "side": side,
        "device_count": int(fx.npu.device_count()),
        "device_name": str(fx.npu.get_device_name(0)),
    }
    for category, label, setup_fn, kw in _case_specs(fx):
        if (
            filter_text
            and filter_text.lower() not in label.lower()
            and filter_text.lower() not in category.lower()
        ):
            continue
        t_kw = {"warmup": 10, "iters": iters, "repeats": 5, "batch": 1}
        t_kw.update(kw)
        if iters != 30 and "iters" in kw:
            t_kw["iters"] = max(1, min(iters, kw["iters"]))
        fn = None
        try:
            fn = setup_fn(fx)
            ms = _measure_ms(fx.sync, fn, **t_kw)
            results[label] = {"category": category, "ms": ms}
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}".splitlines()[0][:180]
            results[label] = {"category": category, "error": err}
        finally:
            fn = None
            gc.collect()
            fx.sync()
            if hasattr(fx.npu, "empty_cache"):
                fx.npu.empty_cache()

    hccl_label = "hccl 2-chip all_reduce 64MiB bf16"
    if (
        not skip_hccl
        and fx.npu.device_count() >= 2
        and (
            not filter_text
            or filter_text.lower() in hccl_label
            or filter_text.lower() in "hccl"
        )
    ):
        hccl_res = _bench_hccl_2chip(side, warmup=5, iters=max(10, iters))
        if isinstance(hccl_res, float):
            results[hccl_label] = {"category": "HCCL 2-Chip", "ms": hccl_res}
        else:
            results[hccl_label] = {"category": "HCCL 2-Chip", "error": hccl_res}

    return {"meta": meta, "results": results}


def _format_markdown(
    torch_data: dict[str, Any], tp_data: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    t_res = torch_data["results"]
    p_res = tp_data["results"]
    labels = list(t_res.keys()) + [k for k in p_res.keys() if k not in t_res]

    lines = [
        "| Category | Workload | `torch_npu` (ms) | `tensorplay-npu` (ms) "
        "| Speedup (`torch/tp`) | Status |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    speedups: list[float] = []
    wins = 0
    losses = 0
    errors = 0

    for label in labels:
        tr = t_res.get(label, {})
        pr = p_res.get(label, {})
        cat = pr.get("category") or tr.get("category") or "-"
        tms = tr.get("ms")
        pms = pr.get("ms")
        if isinstance(tms, (int, float)) and isinstance(pms, (int, float)) and pms > 0:
            sp = tms / pms
            speedups.append(sp)
            if sp >= 1.0:
                wins += 1
                status = "WIN"
            else:
                losses += 1
                status = "TRAIL"
            lines.append(
                f"| {cat} | `{label}` | {tms:.4f} | {pms:.4f} | **{sp:.2f}x** | {status} |"
            )
        else:
            errors += 1
            t_str = f"{tms:.4f}" if isinstance(tms, (int, float)) else tr.get("error", "n/a")
            p_str = f"{pms:.4f}" if isinstance(pms, (int, float)) else pr.get("error", "n/a")
            lines.append(f"| {cat} | `{label}` | {t_str} | {p_str} | - | ERR |")

    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    summary = {
        "paired": len(speedups),
        "wins": wins,
        "losses": losses,
        "errors": errors,
        "geomean_speedup": geomean,
    }
    lines.append("")
    lines.append(
        f"**Summary**: {len(speedups)} paired workloads — **{wins} wins**, {losses} trailing, "
        f"{errors} errors, **geomean speedup {geomean:.3f}x** (`torch_npu / tensorplay-npu`)."
    )
    return "\n".join(lines), summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=["tp", "torch"], help="Run a single framework and print JSON"
    )
    parser.add_argument("-k", dest="filter", help="Substring filter on category or workload label")
    parser.add_argument("--iters", type=int, default=30, help="Timed iterations per sample")
    parser.add_argument("--skip-hccl", action="store_true", help="Skip 2-chip HCCL benchmark")
    parser.add_argument("--json", dest="json_out", help="Write full JSON results to path")
    parser.add_argument("--md", dest="md_out", help="Write Markdown table to path")
    args = parser.parse_args()

    if args.only:
        payload = _run_side(args.only, args.filter, args.iters, args.skip_hccl)
        print(json.dumps(payload))
        return 0

    sides: dict[str, Any] = {}
    for side in ("torch", "tp"):
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--only",
            side,
            "--iters",
            str(args.iters),
        ]
        if args.filter:
            cmd += ["-k", args.filter]
        if args.skip_hccl:
            cmd += ["--skip-hccl"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        json_lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
        if proc.returncode != 0 or not json_lines:
            print(
                f"[{side}] FAILED (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}",
                file=sys.stderr,
            )
            return 1
        sides[side] = json.loads(json_lines[-1])

    md, summary = _format_markdown(sides["torch"], sides["tp"])
    print("=" * 100)
    print(f"Ascend A3 Head-to-Head Benchmark ({sides['tp']['meta']['device_name']}, "
          f"{sides['tp']['meta']['device_count']} chips)")
    print("=" * 100)
    print(md)
    print("=" * 100)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"torch": sides["torch"], "tp": sides["tp"], "summary": summary}, f, indent=2)
    if args.md_out:
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
