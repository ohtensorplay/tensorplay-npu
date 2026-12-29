# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU-mockable tests for Ascend NPU Layer 0 mega-op, graph, and VMM registration."""

from __future__ import annotations

import tensorplay as tp
from tensorplay.accelerator import graphs as accel_graphs
from tensorplay.nn import cache as cache_mod
from tensorplay.ops import mega as mega_ops

from tensorplay_npu import mega_ops as npu_mega
from tensorplay_npu import runtime as npu_runtime


def test_npu_registers_all_canonical_mega_ops_and_unregisters_cleanly() -> None:
    import tensorplay_npu

    was_loaded = tensorplay_npu.is_loaded()
    try:
        summary = npu_mega.register_mega_backend()
        assert summary["backend"] == "npu"
        assert summary["graph_registered"] is True
        assert summary["vmm_registered"] is True
        assert summary["serve_registered"] is True
        assert "npu" in tp.serve.list_serve_backends()

        for op_name in mega_ops.CANONICAL_MEGA_OPS:
            assert mega_ops.has_mega_op(op_name, "npu"), f"missing NPU op: {op_name}"
            fn = mega_ops.resolve_mega_op(op_name, backend="npu")
            assert callable(fn)

        # Verify CPU-mocked execution through explicit backend="npu" override
        x = tp.randn(2, 8)
        w = tp.ones(8)
        y = mega_ops.rms_norm(x, weight=w, eps=1e-5, backend="npu")
        assert y.shape == x.shape

        g_in = tp.randn(2, 16)
        s_out = mega_ops.swiglu(g_in, backend="npu")
        assert s_out.shape == (2, 8)

        # Verify pinned_host_alloc runs cleanly without requiring hardware
        buf = mega_ops.pinned_host_alloc((16,), dtype=tp.float32, backend="npu")
        assert buf.shape == (16,)

        # Verify VMM probe fails soft when NPU library is not loaded and reports bool on silicon
        vmm_ok = cache_mod.is_vmm_available("npu")
        if was_loaded:
            assert isinstance(vmm_ok, bool)
        else:
            assert vmm_ok is False

        # Verify SlabPagedCache fallback activates for NPU when VMM is inactive
        kv_cache = cache_mod.create_paged_cache(
            block_size=4,
            num_pages=4,
            batch_size=2,
            num_kv_heads=2,
            head_dim=8,
            dtype=tp.float32,
            num_layers=1,
            device="cpu",
            prefer_vmm=True,
        )
        assert isinstance(kv_cache, cache_mod.SlabPagedCache)

        # Verify ACLGraph backend is registered under "npu"
        assert tp.accelerator.is_graph_supported("npu") is True
        assert accel_graphs._GRAPH_BACKENDS["npu"].graph_cls is npu_runtime.NPUGraph
    finally:
        npu_mega.unregister_mega_backend()

    for op_name in mega_ops.CANONICAL_MEGA_OPS:
        assert not mega_ops.has_mega_op(op_name, "npu")
    assert "npu" not in accel_graphs._GRAPH_BACKENDS

    if was_loaded:
        npu_mega.register_mega_backend()


def test_npu_bringup_benchmark_dry_run_and_evidence_lock(tmp_path) -> None:
    import json
    import subprocess
    import sys
    from pathlib import Path

    from tp_observability.evidence import OptimizationEvidenceLock

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "benchmarks" / "bench_mega_ops_bringup.py"
    list_proc = subprocess.run(
        [sys.executable, str(script), "--list"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "rms_norm" in list_proc.stdout
    assert "graph_runtime_conv" in list_proc.stdout

    out_dir = tmp_path / "npu_bringup"
    run_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--output-dir",
            str(out_dir),
            "--seal-lock",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(run_proc.stdout)
    assert payload["backend"] == "npu"
    assert len(payload["results"]) == 8
    lock = OptimizationEvidenceLock.load(out_dir / "evidence.lock.json", verify=True)
    assert len(lock.entries) == 1
