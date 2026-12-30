# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for Pangu-Infra optimizations absorbed into tensorplay-npu."""

from __future__ import annotations

from pathlib import Path

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.ops import mega
from tensorplay_npu import distributed as npu_dist
from tensorplay_npu import mega_ops as npu_mega


def test_npu_registers_grouped_sfa_and_mhc() -> None:
    reg = npu_mega.register_mega_ops(priority=10)
    try:
        for op_name in (
            "grouped_sparse_attention",
            "mhc_residual",
            "fused_add_rms_norm",
            "rope_and_cache_write",
            "pack_linear_weight",
            "packed_linear",
            "offset_rms_norm",
            "clipped_swiglu",
            "moe_gating_topk_softmax",
            "moe_init_routing",
            "moe_finalize_routing",
            "matmul_all_reduce",
            "fused_qkv_norm_rope_cache_write",
            "kv_rms_norm_rope_cache",
            "fused_add_rms_norm_dynamic_quant",
        ):
            assert op_name in reg, f"missing NPU mega op: {op_name}"
            assert mega.has_mega_op(op_name, "npu")
    finally:
        npu_mega.unregister_mega_backend()


def test_npu_swiftgmm_and_chunked_fused_ce_offline() -> None:
    tp.manual_seed(3)
    # SwiftGMM GEMV path on small token count
    x = tp.randn((4, 16), dtype=tp.float32)
    w = tp.randn((8, 16, 12), dtype=tp.float32)
    offs = tp.tensor([0, 1, 1, 3, 3, 3, 4, 4], dtype=tp.int32)
    got = npu_mega._npu_grouped_mm(x, w, offs)
    ref = tp.cat([x[0:1] @ w[1], x[1:3] @ w[3], x[3:4] @ w[6]], dim=0)
    assert tp.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Chunked Cube/Vector fused_ce offline path
    h = tp.randn((6, 16), dtype=tp.float32, requires_grad=True)
    lw = tp.randn((130, 16), dtype=tp.float32, requires_grad=True)
    t = tp.randint(0, 130, (6,), dtype=tp.int64)
    loss = npu_mega._npu_fused_ce(h, t, linear_weight=lw, vocab_chunk=32)
    ref_loss = F.cross_entropy(F.linear(h.detach(), lw.detach()), t)
    assert tp.allclose(loss, ref_loss, atol=1e-4, rtol=1e-4)
    loss.backward()
    assert h.grad is not None and lw.grad is not None


def test_flashcomm_overlapper_single_and_chunked_mock(monkeypatch) -> None:
    import tensorplay.distributed as dist

    tp.manual_seed(5)
    x = tp.randn((256, 32), dtype=tp.float32)
    w = tp.randn((32, 16), dtype=tp.float32)
    b = tp.randn((16,), dtype=tp.float32)

    overlapper = npu_dist.FlashCommOverlapper(num_chunks=2, min_tokens_for_split=64, prefer_mc2=False)

    # Single-rank passthrough
    out_single = overlapper.matmul_all_reduce_overlap(x, w, bias=b)
    assert tp.allclose(out_single, x @ w + b, atol=1e-5)

    # Mock 2-rank async AllReduce to verify chunked overlap equivalence
    ar_calls = []

    class _FakeWork:
        def __init__(self, tensor):
            self.tensor = tensor
            self.waited = False

        def wait(self):
            self.waited = True

    def _fake_ar(tensor, group=None, async_op=False):
        ar_calls.append(tuple(tensor.shape))
        tensor.mul_(2.0)  # simulate 2 identical ranks summed
        if async_op:
            return _FakeWork(tensor)
        return None

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "all_reduce", _fake_ar)

    out_ar = overlapper.matmul_all_reduce_overlap(x, w, bias=b)
    assert len(ar_calls) == 2
    assert tp.allclose(out_ar, (x @ w) * 2.0 + b, atol=1e-5)

    # Mock 2-rank async ReduceScatter
    rs_calls = []

    def _fake_rs(out_t, in_t, group=None, async_op=False):
        rs_calls.append((tuple(in_t.shape), tuple(out_t.shape)))
        half = in_t.shape[0] // 2
        out_t.copy_(in_t[:half] * 2.0)
        return _FakeWork(out_t) if async_op else None

    monkeypatch.setattr(dist, "reduce_scatter_tensor", _fake_rs)
    out_rs = overlapper.matmul_reduce_scatter_overlap(x, w, bias=b)
    assert len(rs_calls) == 2
    assert out_rs.shape == (128, 16)


def test_ascendc_pangu_kernels_present_in_cmake() -> None:
    root = Path(__file__).resolve().parents[1] / "ascendc"
    cmake_txt = (root / "CMakeLists.txt").read_text(encoding="utf-8")
    for rel in (
        "kernels/chunked_fused_ce.cpp",
        "host/chunked_fused_ce.cpp",
        "kernels/mhc_residual.cpp",
        "host/mhc_residual.cpp",
        "kernels/mhc_residual_bf16.cpp",
        "host/mhc_residual_bf16.cpp",
        "kernels/rope_kv_cache_bf16.cpp",
        "host/rope_kv_cache_bf16.cpp",
    ):
        assert (root / rel).is_file(), f"missing AscendC source: {rel}"
        assert rel in cmake_txt
