"""2-chip HCCL collective, async overlap, and MC2 tests on Ascend A3.

Spawns 2 real processes (rank 0 -> npu:0, rank 1 -> npu:1) using a local
TCPStore so each rank owns its own NPU chip cleanly.  Skips automatically when
fewer than 2 chips or HCCL are available.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)

tensorplay_npu.load()
if not tp.npu.is_available() or tp.npu.device_count() < 2:
    pytest.skip("requires >= 2 NPU chips", allow_module_level=True)

from tensorplay_npu import distributed as npu_dist  # noqa: E402

if not npu_dist.is_available():
    pytest.skip("HCCL is not available on this host", allow_module_level=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_two_ranks(worker_code: str, timeout: int = 120) -> None:
    port = _free_port()
    procs = []
    for rank in (0, 1):
        env = os.environ.copy()
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(port)
        env["RANK"] = str(rank)
        env["WORLD_SIZE"] = "2"
        env["LOCAL_RANK"] = str(rank)
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", worker_code],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )

    outputs = []
    failed = False
    for rank, p in enumerate(procs):
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
            outputs.append(f"=== rank {rank} TIMEOUT ===\nSTDOUT:\n{out}\nSTDERR:\n{err}")
            failed = True
            continue
        if p.returncode != 0:
            failed = True
            outputs.append(
                f"=== rank {rank} rc={p.returncode} ===\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
    assert not failed, "\n".join(outputs)


def test_hccl_collectives_allreduce_broadcast_gather_scatter_alltoall():
    worker = """
import os
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay_npu

tensorplay_npu.load()
rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
tp.npu.set_device(rank)
dist.init_process_group("hccl", rank=rank, world_size=world)

try:
    dev = f"npu:{rank}"

    # 1. AllReduce (SUM, AVG, MAX, MIN) across fp32, fp16, bf16
    for dtype, tol in ((tp.float32, 1e-5), (tp.float16, 1e-2), (tp.bfloat16, 5e-2)):
        t = tp.full((1024,), float(rank + 1), dtype=dtype, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        tp.npu.synchronize(rank)
        err = (t.cpu().to(tp.float32) - 3.0).abs().max().item()
        assert err <= tol, f"all_reduce SUM {dtype}: err={err}"

    t_max = tp.full((256,), float(rank + 10), dtype=tp.float32, device=dev)
    dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
    tp.npu.synchronize(rank)
    assert (t_max.cpu() - 11.0).abs().max().item() < 1e-5

    t_min = tp.full((256,), float(rank + 10), dtype=tp.float32, device=dev)
    dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
    tp.npu.synchronize(rank)
    assert (t_min.cpu() - 10.0).abs().max().item() < 1e-5

    # 2. Broadcast from rank 0 and rank 1
    b0 = tp.full((512,), 7.5 if rank == 0 else -1.0, dtype=tp.float32, device=dev)
    dist.broadcast(b0, src=0)
    tp.npu.synchronize(rank)
    assert (b0.cpu() - 7.5).abs().max().item() < 1e-5

    b1 = tp.full((512,), 3.25 if rank == 1 else -1.0, dtype=tp.float32, device=dev)
    dist.broadcast(b1, src=1)
    tp.npu.synchronize(rank)
    assert (b1.cpu() - 3.25).abs().max().item() < 1e-5

    # 3. AllGather (list and flat tensor)
    send_ag = tp.full((128,), float(rank + 1), dtype=tp.float32, device=dev)
    out_list = [tp.empty((128,), dtype=tp.float32, device=dev) for _ in range(world)]
    dist.all_gather(out_list, send_ag)
    tp.npu.synchronize(rank)
    assert (out_list[0].cpu() - 1.0).abs().max().item() < 1e-5
    assert (out_list[1].cpu() - 2.0).abs().max().item() < 1e-5

    if hasattr(dist, "all_gather_into_tensor"):
        flat_out = tp.empty((world * 128,), dtype=tp.float32, device=dev)
        dist.all_gather_into_tensor(flat_out, send_ag)
        tp.npu.synchronize(rank)
        assert (flat_out[:128].cpu() - 1.0).abs().max().item() < 1e-5
        assert (flat_out[128:].cpu() - 2.0).abs().max().item() < 1e-5

    # 4. ReduceScatter
    rs_in = [
        tp.full((128,), float(rank + 1), dtype=tp.float32, device=dev),
        tp.full((128,), float(10 * (rank + 1)), dtype=tp.float32, device=dev),
    ]
    rs_out = tp.empty((128,), dtype=tp.float32, device=dev)
    dist.reduce_scatter(rs_out, rs_in, op=dist.ReduceOp.SUM)
    tp.npu.synchronize(rank)
    expected_rs = 3.0 if rank == 0 else 30.0
    assert (rs_out.cpu() - expected_rs).abs().max().item() < 1e-5

    if hasattr(dist, "reduce_scatter_tensor"):
        packed_in = tp.cat(rs_in, dim=0)
        rs_out2 = tp.empty((128,), dtype=tp.float32, device=dev)
        dist.reduce_scatter_tensor(rs_out2, packed_in, op=dist.ReduceOp.SUM)
        tp.npu.synchronize(rank)
        assert (rs_out2.cpu() - expected_rs).abs().max().item() < 1e-5

    # 5. AlltoAll
    if hasattr(dist, "all_to_all_single"):
        a2a_in = tp.cat([
            tp.full((64,), float(rank * 10 + 0), dtype=tp.float32, device=dev),
            tp.full((64,), float(rank * 10 + 1), dtype=tp.float32, device=dev),
        ], dim=0)
        a2a_out = tp.empty((128,), dtype=tp.float32, device=dev)
        dist.all_to_all_single(a2a_out, a2a_in)
        tp.npu.synchronize(rank)
        assert (a2a_out[:64].cpu() - float(0 * 10 + rank)).abs().max().item() < 1e-5
        assert (a2a_out[64:].cpu() - float(1 * 10 + rank)).abs().max().item() < 1e-5

    # 6. Barrier
    dist.barrier()
finally:
    dist.destroy_process_group()
"""
    _run_two_ranks(worker)


def test_hccl_async_work_overlap_with_compute():
    worker = """
import os
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay_npu

tensorplay_npu.load()
rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
tp.npu.set_device(rank)
dist.init_process_group("hccl", rank=rank, world_size=world)

try:
    dev = f"npu:{rank}"
    comm_tensor = tp.full((1024 * 1024,), float(rank + 1), dtype=tp.float32, device=dev)
    a = tp.ones((512, 512), dtype=tp.float16, device=dev) * 0.5
    b = tp.ones((512, 512), dtype=tp.float16, device=dev) * 2.0

    # Launch async AllReduce and overlap with independent matmul on default stream
    work = dist.all_reduce(comm_tensor, op=dist.ReduceOp.SUM, async_op=True)
    assert work is not None
    c = a @ b
    work.wait()
    tp.npu.synchronize(rank)

    assert (comm_tensor.cpu() - 3.0).abs().max().item() < 1e-4
    assert (c.cpu().to(tp.float32) - 512.0).abs().max().item() < 1e-1
finally:
    dist.destroy_process_group()
"""
    _run_two_ranks(worker)


def test_hccl_mc2_matmul_all_reduce_if_available():
    if not hasattr(npu_dist, "matmul_all_reduce"):
        pytest.skip("MC2 matmul_all_reduce not exposed in tensorplay_npu.distributed")

    worker = """
import os
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay_npu
from tensorplay_npu import distributed as npu_dist

tensorplay_npu.load()
rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
tp.npu.set_device(rank)
dist.init_process_group("hccl", rank=rank, world_size=world)

try:
    dev = f"npu:{rank}"
    tp.manual_seed(10 + rank)
    x = (tp.randn(64, 128) * 0.2).to(tp.float16).to(dev)
    w = (tp.randn(128, 64) * 0.2).to(tp.float16).to(dev)

    got = npu_dist.matmul_all_reduce(x, w)
    ref = x @ w
    dist.all_reduce(ref, op=dist.ReduceOp.SUM)
    tp.npu.synchronize(rank)

    err = (got.cpu().to(tp.float32) - ref.cpu().to(tp.float32)).abs().max().item()
    assert err < 5e-2, f"MC2 matmul_all_reduce max_err={err}"

    # Native A3 MC2 MatmulReduceScatter
    if hasattr(npu_dist, "matmul_reduce_scatter"):
        x_rs = (tp.randn(128, 128) * 0.2).to(tp.float16).to(dev)
        w_rs = (tp.randn(128, 64) * 0.2).to(tp.float16).to(dev)
        got_rs = npu_dist.matmul_reduce_scatter(x_rs, w_rs)
        full_ref = x_rs @ w_rs
        ref_rs = tp.empty((64, 64), dtype=tp.float16, device=dev)
        npu_dist.reduce_scatter_tensor(ref_rs, full_ref, op=dist.ReduceOp.SUM)
        tp.npu.synchronize(rank)
        err_rs = (got_rs.cpu().to(tp.float32) - ref_rs.cpu().to(tp.float32)).abs().max().item()
        assert err_rs < 5e-2, f"MC2 matmul_reduce_scatter max_err={err_rs}"

    # Native A3 MC2 AllGatherMatmul
    if hasattr(npu_dist, "all_gather_matmul"):
        x_ag = (tp.randn(64, 128) * 0.2).to(tp.float16).to(dev)
        w_ag = (tp.randn(128, 64) * 0.2).to(tp.float16).to(dev)
        got_ag, gathered_ag = npu_dist.all_gather_matmul(x_ag, w_ag)
        ref_gather = tp.empty((128, 128), dtype=tp.float16, device=dev)
        npu_dist.all_gather_into_tensor(ref_gather, x_ag)
        ref_ag = ref_gather @ w_ag
        tp.npu.synchronize(rank)
        err_ag = (got_ag.cpu().to(tp.float32) - ref_ag.cpu().to(tp.float32)).abs().max().item()
        assert err_ag < 5e-2, f"MC2 all_gather_matmul max_err={err_ag}"
        assert gathered_ag is not None
        assert (gathered_ag.cpu().to(tp.float32) - ref_gather.cpu().to(tp.float32)).abs().max().item() < 1e-4
finally:
    dist.destroy_process_group()
"""
    _run_two_ranks(worker)
