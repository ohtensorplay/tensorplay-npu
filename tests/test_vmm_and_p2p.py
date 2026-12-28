"""Tests for VMM expandable-segments allocator and A3 dual-chip P2P transfers.

Needs an Ascend NPU with CANN 9.2+; dual-chip P2P tests skip cleanly when fewer
than 2 chips are visible.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)

tensorplay_npu.load()
if not tp.npu.is_available():
    pytest.skip("no NPU device", allow_module_level=True)


# -- VMM expandable segments -------------------------------------------------

def test_vmm_expandable_segments_subprocess():
    """Verify TP_NPU_ALLOC_CONF=expandable_segments:True works end-to-end."""
    script = """
import json
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
backend = tp.npu.get_allocator_backend()

# Allocate/free varied sizes to stress segment expansion and reuse
tensors = [
    tp.full((mb * 256 * 1024,), float(i + 1), dtype=tp.float32, device="npu")
    for i, mb in enumerate((2, 4, 8, 16, 32, 64))
]

# Check data integrity across all allocated blocks
sums = [float(t[0].cpu().item()) for t in tensors]
assert sums == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], sums

# Free alternating blocks, then allocate a larger contiguous block
del tensors[1], tensors[3]
tp.npu.synchronize()
big = tp.ones((48 * 256 * 1024,), dtype=tp.float32, device="npu") * 9.0
assert float(big[-1].cpu().item()) == 9.0

allocated_peak = tp.npu.max_memory_allocated()
reserved_now = tp.npu.memory_reserved()
del tensors, big
tp.npu.synchronize()
tp.npu.empty_cache()
allocated_after = tp.npu.memory_allocated()
reserved_after = tp.npu.memory_reserved()

print(json.dumps({
    "backend": backend,
    "allocated_peak": allocated_peak,
    "reserved_now": reserved_now,
    "allocated_after": allocated_after,
    "reserved_after": reserved_after,
}))
"""
    env = os.environ.copy()
    env["TP_NPU_ALLOC_CONF"] = "expandable_segments:True"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"VMM subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert lines, f"No JSON output:\n{proc.stdout}"
    data = json.loads(lines[-1])
    assert data["allocated_peak"] >= (126 << 20)
    assert data["allocated_after"] == 0
    assert data["reserved_after"] <= data["reserved_now"]


def test_memory_stats_under_allocation_churn():
    tp.npu.empty_cache()
    tp.npu.reset_peak_memory_stats()
    base_alloc = tp.npu.memory_allocated()

    bufs = [tp.empty((1 << 20) * (k + 1), dtype=tp.uint8, device="npu") for k in range(4)]
    mid_alloc = tp.npu.memory_allocated()
    assert mid_alloc - base_alloc >= (10 << 20)

    free_bytes, total_bytes = tp.npu.mem_get_info()
    assert total_bytes > 0
    assert 0 <= free_bytes <= total_bytes

    del bufs
    tp.npu.synchronize()
    assert tp.npu.memory_allocated() == base_alloc
    assert tp.npu.max_memory_allocated() >= mid_alloc

    tp.npu.empty_cache()
    stats = tp.npu.memory_stats()
    assert stats["allocated_bytes.all.current"] == base_alloc


# -- Dual-chip P2P transfers (npu:0 <-> npu:1) -------------------------------

@pytest.mark.skipif(tp.npu.device_count() < 2, reason="requires >= 2 NPU chips")
def test_dual_chip_can_device_access_peer():
    if not hasattr(tp.npu, "can_device_access_peer"):
        pytest.skip("can_device_access_peer not exposed")
    assert tp.npu.can_device_access_peer(0, 1) is True
    assert tp.npu.can_device_access_peer(1, 0) is True


@pytest.mark.skipif(tp.npu.device_count() < 2, reason="requires >= 2 NPU chips")
@pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16, tp.int32])
@pytest.mark.parametrize("numel", [16, 4096, 1 << 20])
def test_dual_chip_p2p_copy_bidirectional(dtype, numel):
    tp.manual_seed(123)
    if dtype == tp.int32:
        host = tp.randint(-100, 100, (numel,), dtype=tp.int32)
    else:
        host = tp.randn(numel, dtype=tp.float32).to(dtype)

    t0 = host.to("npu:0")
    t1 = t0.to("npu:1")
    assert t1.device.type == "npu" and t1.device.index == 1
    assert tp.equal(t1.cpu(), host)

    # Modify on npu:1 and copy back to npu:0
    if dtype.is_floating_point:
        t1_mod = t1 + 1.0
        expected_back = (host.to(tp.float32) + 1.0).to(dtype)
    else:
        t1_mod = t1 + 1
        expected_back = host + 1

    t0_back = t1_mod.to("npu:0")
    assert t0_back.device.type == "npu" and t0_back.device.index == 0
    tp.npu.synchronize(0)
    tp.npu.synchronize(1)
    assert tp.equal(t0_back.cpu(), expected_back)


@pytest.mark.skipif(tp.npu.device_count() < 2, reason="requires >= 2 NPU chips")
def test_dual_chip_p2p_copy_inplace_and_non_contiguous():
    tp.manual_seed(456)
    host = tp.randn(64, 128, dtype=tp.float32)
    src0 = host.to("npu:0")
    dst1 = tp.empty(128, 64, dtype=tp.float32, device="npu:1")
    dst1.copy_(src0.t())
    tp.npu.synchronize(0)
    tp.npu.synchronize(1)
    assert tp.equal(dst1.cpu(), host.t())


@pytest.mark.skipif(tp.npu.device_count() < 2, reason="requires >= 2 NPU chips")
def test_dual_chip_p2p_bandwidth_exceeds_host_bounce():
    """64 MiB npu:0 -> npu:1 direct P2P copy should easily exceed CPU-bounce speeds."""
    numel = 16 * 1024 * 1024  # 64 MiB float32
    src = tp.randn(numel, dtype=tp.float32, device="npu:0")
    dst = tp.empty(numel, dtype=tp.float32, device="npu:1")

    for _ in range(5):
        dst.copy_(src)
    tp.npu.synchronize(0)
    tp.npu.synchronize(1)

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    tp.npu.synchronize(0)
    tp.npu.synchronize(1)
    elapsed = (time.perf_counter() - t0) / iters
    gb_per_s = (64.0 / 1024.0) / elapsed
    # Even conservative PCIe/HCCS P2P should exceed 5 GB/s (HCCS on A3 is >> 50 GB/s).
    assert gb_per_s > 5.0, f"P2P bandwidth too low ({gb_per_s:.2f} GB/s); check for CPU bounce"
