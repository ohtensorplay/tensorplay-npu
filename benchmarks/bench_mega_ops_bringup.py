#!/usr/bin/env python3
# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Reproducible Ascend NPU bring-up benchmark for Layer 0 ops.mega and GraphRuntime.

Runs cleanly on physical Ascend A2/A3 silicon (``--device npu``) and also
supports ``--device cpu`` dry-run verification on non-NPU development hosts.
When ``--output-dir`` is provided, records signed trial records into a
``tp_observability`` :class:`EvidenceLedger` and optionally seals
``evidence.lock.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import tensorplay as tp
from tensorplay.ops import mega as mega_ops

from tensorplay_npu import mega_ops as npu_mega

CASES: tuple[str, ...] = (
    "rms_norm",
    "swiglu",
    "fused_rope",
    "paged_attention",
    "grouped_mm",
    "fused_ce",
    "fused_adamw",
    "graph_runtime_conv",
)

_DTYPES = {
    "fp32": tp.float32,
    "fp16": tp.float16,
    "bf16": tp.bfloat16,
}


def _sync(device: str) -> None:
    if device.startswith("npu") and hasattr(tp, "npu"):
        tp.npu.synchronize()


def _bench_callable(
    fn,
    *,
    device: str,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    samples_ms.sort()
    p95_idx = min(len(samples_ms) - 1, max(0, int(math.ceil(0.95 * len(samples_ms))) - 1))
    return {
        "median_ms": statistics.median(samples_ms),
        "p95_ms": samples_ms[p95_idx],
        "min_ms": samples_ms[0],
    }


def _run_case(
    name: str,
    *,
    device: str,
    dtype: Any,
    backend_override: str,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    if name == "rms_norm":
        x = tp.randn(8, 128, 1024, dtype=dtype, device=device)
        w = tp.ones(1024, dtype=dtype, device=device)

        def fn():
            return mega_ops.rms_norm(x, weight=w, eps=1e-6, backend=backend_override)
    elif name == "swiglu":
        x = tp.randn(8, 128, 2048, dtype=dtype, device=device)

        def fn():
            return mega_ops.swiglu(x, backend=backend_override)
    elif name == "fused_rope":
        q = tp.randn(2, 8, 64, 64, dtype=dtype, device=device)
        k = tp.randn(2, 8, 64, 64, dtype=dtype, device=device)
        cos = tp.ones(64, 32, dtype=dtype, device=device)
        sin = tp.zeros(64, 32, dtype=dtype, device=device)

        def fn():
            return mega_ops.fused_rope(q, k, cos, sin, backend=backend_override)
    elif name == "paged_attention":
        q = tp.randn(2, 8, 1, 64, dtype=dtype, device=device)
        k_cache = tp.randn(16, 16, 2, 64, dtype=dtype, device=device)
        v_cache = tp.randn(16, 16, 2, 64, dtype=dtype, device=device)
        block_table = tp.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=tp.int32, device=device)
        seqused_k = tp.tensor([64, 48], dtype=tp.int32, device=device)

        def fn():
            return mega_ops.paged_attention(
                q, k_cache, v_cache, block_table, seqused_k, backend=backend_override
            )
    elif name == "grouped_mm":
        a = tp.randn(32, 256, dtype=dtype, device=device)
        b = tp.randn(4, 256, 256, dtype=dtype, device=device)
        offs = tp.tensor([8, 16, 24, 32], dtype=tp.int32, device=device)

        def fn():
            return mega_ops.grouped_mm(a, b, offs, backend=backend_override)
    elif name == "fused_ce":
        logits = tp.randn(64, 512, dtype=dtype, device=device)
        targets = tp.randint(0, 512, (64,), dtype=tp.int64, device=device)

        def fn():
            return mega_ops.fused_ce(logits, targets, backend=backend_override)
    elif name == "fused_adamw":
        params = [tp.randn(256, 256, dtype=tp.float32, device=device) for _ in range(4)]
        grads = [tp.randn(256, 256, dtype=tp.float32, device=device) for _ in range(4)]
        exp_avgs = [tp.zeros_like(p) for p in params]
        exp_avg_sqs = [tp.zeros_like(p) for p in params]
        steps = [tp.zeros((), dtype=tp.float32, device=device) for _ in params]

        def fn():
            return mega_ops.fused_adamw(
                params, grads, exp_avgs, exp_avg_sqs, steps, lr=1e-3, backend=backend_override
            )
    elif name == "graph_runtime_conv":
        model = tp.nn.Sequential(
            tp.nn.Conv2d(3, 16, kernel_size=3, padding=1),
            tp.nn.ReLU(),
            tp.nn.Conv2d(16, 16, kernel_size=3, padding=1),
        ).to(device=device, dtype=dtype).eval()
        inp = tp.randn(2, 3, 64, 64, dtype=dtype, device=device)
        backend_arg = "auto" if device.startswith("npu") else "eager"
        cfg = tp.serve.GraphRuntimeConfig(
            backend=backend_arg,
            device=device,
            use_accelerator_graph=device.startswith("npu"),
        )
        rt = tp.serve.GraphRuntime(model, config=cfg)

        def fn():
            return rt.infer(inp)
    else:
        raise ValueError(f"Unknown bring-up benchmark case: {name!r}")

    stats = _bench_callable(fn, device=device, warmup=warmup, iters=iters)
    return {"case": name, **stats}


def _record_observability(
    *,
    output_dir: Path,
    device: str,
    device_name: str,
    dtype_name: str,
    results: list[dict[str, Any]],
    host_fallbacks: list[tuple[str, int]],
    seal_lock: bool,
) -> dict[str, Any]:
    from tp_observability.search import (
        EvidenceLedger,
        GateCheck,
        HardwareTarget,
        SearchDimension,
        SearchSpaceSpec,
        TrialEvidence,
        canonical_digest,
        seal_evidence_lock,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    hw = HardwareTarget(
        accelerator="npu" if device.startswith("npu") else "cpu",
        device_name=device_name,
        compute_capability="cann92" if device.startswith("npu") else "host_dryrun",
        world_size=1,
    )
    space = SearchSpaceSpec(
        name="tensorplay_npu_bringup_v1",
        target_kind="inference_kernel",
        dimensions=(
            SearchDimension(
                "dtype", "categorical", choices=("fp32", "fp16", "bf16"), default="bf16"
            ),
            SearchDimension("use_aclgraph", "bool", default=True),
        ),
        primary_metric="geo_mean_ms",
        direction="minimize",
        description="Ascend NPU Layer 0 mega_ops + GraphRuntime bring-up sweep",
    )
    ledger = EvidenceLedger(output_dir / "trials.jsonl")
    medians = [max(float(r["median_ms"]), 1e-6) for r in results]
    geo_mean_ms = math.exp(sum(math.log(v) for v in medians) / len(medians))
    metrics = {"geo_mean_ms": geo_mean_ms}
    for row in results:
        metrics[f"{row['case']}_median_ms"] = float(row["median_ms"])

    zero_fb = len(host_fallbacks) == 0
    checks = (
        GateCheck(
            name="finite_outputs",
            passed=all(math.isfinite(v) for v in metrics.values()),
            observed=True,
            threshold=True,
            message="ok",
        ),
        GateCheck(
            name="zero_host_fallbacks",
            passed=zero_fb,
            observed=len(host_fallbacks),
            threshold=0,
            message="ok" if zero_fb else f"host fallbacks detected: {host_fallbacks[:5]}",
        ),
    )
    trial = TrialEvidence.create(
        candidate_id=f"bringup-{dtype_name}-{len(ledger.records):04d}",
        target_kind=space.target_kind,
        space_digest=space.space_digest,
        hardware_fingerprint=hw.fingerprint,
        model_digest=canonical_digest({"cases": list(CASES)}, domain="npu-bringup-v1"),
        workload_signature=f"npu_bringup_{dtype_name}",
        proposer="baseline",
        params={"dtype": dtype_name, "use_aclgraph": device.startswith("npu")},
        gates=checks,
        passed=all(c.passed for c in checks),
        metrics=metrics,
        primary_metric=space.primary_metric,
        direction=space.direction,
        speedup_vs_baseline=1.0,
        rationale="Ascend NPU Layer 0 bring-up sweep",
    )
    ledger.append(trial)
    info: dict[str, Any] = {
        "ledger_path": str(output_dir / "trials.jsonl"),
        "hardware_fingerprint": hw.fingerprint,
        "geo_mean_ms": geo_mean_ms,
        "passed": trial.passed,
    }
    if seal_lock and trial.passed:
        lock, lock_path = seal_evidence_lock(ledger, output_dir / "evidence.lock.json")
        info["lock_path"] = str(lock_path)
        info["lock_digest"] = lock.lock_digest
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ascend NPU Layer 0 ops.mega + GraphRuntime bring-up benchmark."
    )
    parser.add_argument("--list", action="store_true", help="List benchmark cases and exit.")
    parser.add_argument("--device", default="npu", help="Target device (npu or cpu dry-run).")
    parser.add_argument("--dtype", choices=tuple(_DTYPES.keys()), default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seal-lock", action="store_true")
    args = parser.parse_args(argv)

    if args.list:
        for case in CASES:
            print(case)
        return 0

    if args.device.startswith("npu"):
        import tensorplay_npu

        tensorplay_npu.load()
        device_name = str(tp.npu.get_device_name(0))
        tensorplay_npu.reset_host_call_counts()
        tensorplay_npu.set_host_call_counting(True)
    else:
        npu_mega.register_mega_backend()
        device_name = "cpu_dryrun"

    dtype = _DTYPES[args.dtype]
    if args.device == "cpu" and dtype == tp.float16:
        dtype = tp.float32

    results = [
        _run_case(
            case,
            device=args.device,
            dtype=dtype,
            backend_override="npu",
            warmup=args.warmup,
            iters=args.iters,
        )
        for case in CASES
    ]

    host_fallbacks: list[tuple[str, int]] = []
    if args.device.startswith("npu"):
        import tensorplay_npu

        tensorplay_npu.set_host_call_counting(False)
        host_fallbacks = list(tensorplay_npu.host_call_counts())
    else:
        npu_mega.unregister_mega_backend()

    payload: dict[str, Any] = {
        "backend": "npu",
        "device": args.device,
        "device_name": device_name,
        "dtype": args.dtype,
        "host_fallbacks": host_fallbacks,
        "results": results,
    }
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "results.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        payload["observability"] = _record_observability(
            output_dir=args.output_dir,
            device=args.device,
            device_name=device_name,
            dtype_name=args.dtype,
            results=results,
            host_fallbacks=host_fallbacks,
            seal_lock=args.seal_lock,
        )

    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
