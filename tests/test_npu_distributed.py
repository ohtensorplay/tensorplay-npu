"""Unit tests for tensorplay-npu HCCL distributed backend registration and contracts."""

from __future__ import annotations

import pytest


def test_hccl_backend_registers_with_tensorplay_distributed() -> None:
    from tensorplay.distributed import distributed_core as dc
    from tensorplay_npu import distributed as npu_dist

    npu_dist.register()
    assert "hccl" in dc.Backend.backend_list
    assert npu_dist.is_available() is False or npu_dist.is_available() is True


def test_hccl_dtype_and_reduce_mappings() -> None:
    import tensorplay as tp
    from tensorplay_npu import distributed as npu_dist

    assert npu_dist._dtype_code(tp.zeros((1,), dtype=tp.float32)) == 6
    assert npu_dist._dtype_code(tp.zeros((1,), dtype=tp.bfloat16)) == 7
    assert npu_dist._reduce_code(0) == (0, 1.0)
    assert npu_dist._reduce_code(1) == (0, None)
    with pytest.raises(ValueError):
        npu_dist._reduce_code(999)
