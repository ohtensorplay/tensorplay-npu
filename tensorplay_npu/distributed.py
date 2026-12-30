"""Next-generation async HCCL process group and MC2 fused collectives for Ascend NPU.

Registers the ``"hccl"`` distributed backend with ``tensorplay.distributed`` so
multi-chip Ascend A3 / 910B / 950 runs use native Huawei HCCL collectives on a
dedicated communication stream with NPU event synchronization (enabling true
compute-communication overlap with zero device-wide stalls) and native CANN 9.2
MC2 ``matmul_all_reduce``::

    import tensorplay.distributed as dist
    import tensorplay_npu  # registers the "hccl" backend

    dist.init_process_group("hccl")
    work = dist.all_reduce(x, async_op=True)
    # ... overlapped compute on the default stream ...
    work.wait()
"""

from __future__ import annotations

import ctypes
import functools
from typing import Any, List, Optional, Sequence

from . import _library

__all__ = [
    "FlashCommOverlapper",
    "all_gather_into_tensor",
    "all_gather_matmul",
    "all_to_all_single",
    "barrier",
    "create_process_group",
    "get_comm_name",
    "is_available",
    "matmul_all_reduce",
    "matmul_reduce_scatter",
    "reduce_scatter_tensor",
    "register",
]

_MC2_MM_AR_UNSUPPORTED = False
_MC2_MM_RS_UNSUPPORTED = False
_MC2_AG_MM_UNSUPPORTED = False

_DTYPE_CODES = {
    "uint8": 0,
    "int8": 1,
    "int16": 2,
    "int32": 3,
    "int64": 4,
    "float16": 5,
    "float32": 6,
    "bfloat16": 7,
    "uint64": 8,
    "float64": 9,
    "float8_e4m3fn": 10,
    "float8_e5m2": 11,
}

_SUM_CODE, _PROD_CODE, _MAX_CODE, _MIN_CODE = 0, 1, 2, 3
_REDUCTIONS = {
    0: (_SUM_CODE, 1.0),   # SUM
    1: (_SUM_CODE, None),  # AVG -> SUM / world
    2: (_PROD_CODE, 1.0),  # PRODUCT
    3: (_MIN_CODE, 1.0),   # MIN
    4: (_MAX_CODE, 1.0),   # MAX
}


@functools.lru_cache(maxsize=1)
def _bindings():
    lib = _library()
    ptr = ctypes.c_void_p
    size = ctypes.c_size_t
    cint = ctypes.c_int
    u64 = ctypes.c_uint64
    i64 = ctypes.c_int64
    u64p = ctypes.POINTER(u64)
    i64p = ctypes.POINTER(i64)
    cstr = ctypes.c_char_p

    def declare(name: str, argtypes: list, restype=cint):
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    declare("tp_npu_hccl_available", [])
    declare("tp_npu_hccl_root_info_bytes", [])
    declare("tp_npu_hccl_get_root_info", [ptr])
    declare("tp_npu_hccl_comm_init", [cint, cint, cint, ptr, ctypes.POINTER(ptr)])
    declare("tp_npu_hccl_comm_destroy", [ptr])
    declare("tp_npu_hccl_get_comm_name", [ptr, cstr, cint])
    declare("tp_npu_hccl_has_barrier", [])
    declare("tp_npu_hccl_all_reduce_stream", [ptr, ptr, size, cint, cint, cint, ptr, u64])
    declare("tp_npu_hccl_broadcast_stream", [ptr, size, cint, cint, cint, ptr, u64])
    declare("tp_npu_hccl_reduce_stream", [ptr, ptr, size, cint, cint, cint, cint, ptr, u64])
    declare("tp_npu_hccl_all_gather_stream", [ptr, ptr, size, cint, cint, ptr, u64])
    declare("tp_npu_hccl_reduce_scatter_stream", [ptr, ptr, size, cint, cint, cint, ptr, u64])
    declare("tp_npu_hccl_send_stream", [ptr, size, cint, cint, cint, ptr, u64])
    declare("tp_npu_hccl_recv_stream", [ptr, size, cint, cint, cint, ptr, u64])
    declare("tp_npu_hccl_all_to_all_stream", [ptr, ptr, size, cint, cint, ptr, u64])
    declare(
        "tp_npu_hccl_all_to_all_v_stream",
        [ptr, u64p, u64p, ptr, u64p, u64p, cint, cint, ptr, u64],
    )
    declare("tp_npu_hccl_barrier_stream", [cint, ptr, u64])
    declare("tp_npu_hccl_synchronize_stream", [cint, u64])
    declare("tp_npu_hccl_synchronize", [cint])
    declare("tp_npu_hccl_last_error", [], cstr)

    # Fused AddRMSNorm, AddLayerNorm, DynamicQuant, QuantMatmul, MC2 MatmulAllReduce
    declare(
        "tp_npu_add_rms_norm",
        [
            ptr, i64p, i64p, cint, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            ctypes.c_double,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            cint,
        ],
    )
    declare(
        "tp_npu_add_layer_norm",
        [
            ptr, i64p, i64p, cint, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            ctypes.c_double, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            cint,
        ],
    )
    declare(
        "tp_npu_dynamic_quant",
        [
            ptr, i64p, i64p, cint, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint, cint,
            ptr, i64p, i64p, cint,
            ptr, i64p, i64p, cint,
            cint,
        ],
    )
    declare(
        "tp_npu_quant_matmul",
        [
            ptr, i64p, i64p, cint, cint,
            ptr, i64p, i64p, cint, cint,
            ptr, i64p, i64p, cint, cint,
            ptr, i64p, i64p, cint, cint,
            ptr, i64p, i64p, cint, cint,
            cint, cint, i64,
            ptr, i64p, i64p, cint, cint,
            cint,
        ],
    )
    declare("tp_npu_matmul_all_reduce_available", [])
    declare(
        "tp_npu_matmul_all_reduce",
        [
            ptr, i64p, i64p, cint, cint,   # x1
            ptr, i64p, i64p, cint,          # x2
            ptr, i64p, i64p, cint,          # bias (optional)
            ptr, i64p, i64p, cint,          # out
            cstr, cstr, i64, i64, cint,     # group, reduce_op, comm_turn, stream_mode, device
        ],
    )
    declare("tp_npu_matmul_reduce_scatter_available", [])
    declare(
        "tp_npu_matmul_reduce_scatter",
        [
            ptr, i64p, i64p, cint, cint,   # x1
            ptr, i64p, i64p, cint,          # x2
            ptr, i64p, i64p, cint,          # bias (optional)
            ptr, i64p, i64p, cint,          # out
            cstr, cstr, i64, i64, cint,     # group, reduce_op, comm_turn, stream_mode, device
        ],
    )
    declare("tp_npu_all_gather_matmul_available", [])
    declare(
        "tp_npu_all_gather_matmul",
        [
            ptr, i64p, i64p, cint, cint,   # x1
            ptr, i64p, i64p, cint,          # x2
            ptr, i64p, i64p, cint,          # bias (optional)
            ptr, i64p, i64p, cint,          # out
            ptr, i64p, i64p, cint,          # gather_out (optional)
            cstr, i64, i64, i64, cint,      # group, gather_index, comm_turn, stream_mode, device
        ],
    )
    declare("tp_npu_paged_attention_fia_v5_available", [])
    declare(
        "tp_npu_paged_attention_fia_v5",
        [
            ptr, i64p, i64p, cint, cint,   # q
            ptr, i64p, i64p, cint,          # k_cache
            ptr, i64p, i64p, cint,          # v_cache
            ptr, i64p, i64p, cint,          # block_table
            i64p, cint,                     # actual_seq_kv, len
            i64p, cint,                     # actual_seq_q, len
            i64, i64, ctypes.c_double,      # num_heads, num_kv_heads, scale
            i64, i64, i64, i64,             # block_size, sparse_mode, pre_tokens, next_tokens
            i64, cstr,                      # inner_precise, input_layout
            ptr, i64p, i64p, cint,          # out
            cint,                           # device
        ],
    )
    declare("tp_npu_varlen_flash_attn_available", [])
    declare(
        "tp_npu_varlen_flash_attn",
        [
            ptr, i64p, i64p, cint, cint,   # q
            ptr, i64p, i64p, cint,          # k
            ptr, i64p, i64p, cint,          # v
            i64p, cint,                     # actual_seq_q, len
            i64p, cint,                     # actual_seq_kv, len
            i64, ctypes.c_double,           # num_heads, scale
            i64, i64, i64, i64,             # sparse_mode, pre_tokens, next_tokens, inner_precise
            ptr, i64p, i64p, cint,          # softmax_max
            ptr, i64p, i64p, cint,          # softmax_sum
            ptr, i64p, i64p, cint,          # out
            cint,                           # device
        ],
    )
    declare("tp_npu_cross_entropy_loss_available", [])
    declare(
        "tp_npu_cross_entropy_loss",
        [
            ptr, i64p, i64p, cint, cint,   # input
            ptr, i64p, i64p, cint, cint,   # target
            ptr, i64p, i64p, cint, cint,   # weight (optional)
            cstr, i64, ctypes.c_double,    # reduction, ignore_index, label_smoothing
            ptr, i64p, i64p, cint, cint,   # loss
            ptr, i64p, i64p, cint, cint,   # log_prob
            ptr, i64p, i64p, cint,          # zloss
            ptr, i64p, i64p, cint,          # lse
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_gdn_chunk_scan_fwd",
        [
            ptr, ptr, ptr,                  # value, kc_qs, attn
            ptr, ptr,                       # last_exp, kd
            ptr, ptr, ptr,                  # states_hist, v_new, out
            ptr, ptr, ptr, ptr,             # st_lo, both, tmp_s_lo, tmp_s_f32
            i64, i64, i64, i64, i64,        # nc, bh, c_len, dk, dv
            cint, cint,                     # mat_dtype_code, device
        ],
    )
    declare(
        "tp_npu_gdn_chunk_scan_bwd",
        [
            ptr, ptr, ptr,                  # grad_out, qs_nkc, attn
            ptr, ptr, ptr, ptr,             # last_exp, kd, states_hist, v_new
            ptr,                            # d_state
            ptr, ptr, ptr,                  # grad_attn, grad_v_new, grad_qs_kc
            ptr, ptr,                       # grad_le, grad_kd
            ptr, ptr, ptr,                  # st_lo, dst_lo, go_gvn
            ptr, ptr,                       # tmp_s_lo, tmp_s_f32
            i64, i64, i64, i64, i64,        # nc, bh, c_len, dk, dv
            cint, cint,                     # mat_dtype_code, device
        ],
    )
    declare(
        "tp_npu_mm_nz",
        [
            ptr, i64, i64,                  # x, m, k
            ptr, i64,                       # w_nz, n
            cint,                           # dtype_code
            ptr,                            # out
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_gemma_rms_norm",
        [
            ptr, i64p, i64p, cint, cint,    # x
            ptr, i64p, i64p, cint,          # gamma
            ctypes.c_double,                # epsilon
            ptr, i64p, i64p, cint,          # y
            ptr, i64p, i64p, cint,          # rstd
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_clipped_swiglu",
        [
            ptr, i64p, i64p, cint, cint,    # x
            i64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            cint,  # dim, alpha, limit, bias, interleaved
            ptr, i64p, i64p, cint,          # out
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_moe_gating_topk_softmax",
        [
            ptr, i64p, i64p, cint, cint,    # x
            i64, i64,                       # k, renorm
            ptr, i64p, i64p, cint,          # y
            ptr, i64p, i64p, cint,          # expert_idx
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_moe_init_routing_v2",
        [
            ptr, i64p, i64p, cint, cint,    # x
            ptr, i64p, i64p, cint,          # expert_idx
            i64,
            i64,
            i64,
            i64,
            i64,  # active_num, expert_capacity, expert_num, drop_pad, flag
            ptr, i64p, i64p, cint,          # expanded_x
            ptr, i64p, i64p, cint,          # expanded_row_idx
            ptr, i64p, i64p, cint,          # expert_tokens_count_or_cumsum
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_moe_finalize_routing_v2",
        [
            ptr, i64p, i64p, cint, cint,    # expanded_x
            ptr, i64p, i64p, cint,          # expanded_row_idx
            ptr, i64p, i64p, cint,          # skip1 (optional)
            ptr, i64p, i64p, cint, cint,    # scales (optional)
            ptr, i64p, i64p, cint,          # expert_idx (optional)
            i64,                            # drop_pad_mode
            ptr, i64p, i64p, cint,          # out
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_weight_quant_matmul_v2",
        [
            ptr, i64p, i64p, cint, cint,    # x
            ptr, i64p, i64p, cint, cint,    # weight
            ptr, i64p, i64p, cint, cint,    # antiquant_scale
            ptr, i64p, i64p, cint,          # antiquant_offset (optional)
            ptr, i64p, i64p, cint, cint,    # bias (optional)
            cint,                           # antiquant_group_size
            ptr, i64p, i64p, cint,          # out
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_grouped_mm_nz",
        [
            ptr, i64, i64,                  # x, m, k
            ptr, i64, i64,                  # w_nz, e, n
            ptr, i64,                       # group_list (int64), gl_len
            cint,                           # dtype_code
            ptr,                            # out
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_scatter_pa_kv_cache",
        [
            ptr, i64p, i64p, cint, cint,    # k
            ptr, i64p, i64p, cint,          # kc
            ptr, i64p, i64p, cint, cint,    # slot_mapping
            ptr, i64p, i64p, cint,          # v
            ptr, i64p, i64p, cint,          # vc
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_sparse_flash_attention",
        [
            ptr, i64p, i64p, cint, cint,    # q
            ptr, i64p, i64p, cint,          # k
            ptr, i64p, i64p, cint,          # v
            ptr, i64p, i64p, cint,          # sparse_indices
            ptr, i64p, i64p, cint,          # block_table (optional)
            ptr, i64p, i64p, cint,          # actual_seq_q (optional)
            ptr, i64p, i64p, cint,          # actual_seq_kv (optional)
            ptr, i64p, i64p, cint,          # query_rope (optional)
            ptr, i64p, i64p, cint,          # key_rope (optional)
            ctypes.c_double, i64,           # scale, sparse_block_size
            cstr, cstr,                     # layout_q, layout_kv
            i64, i64, i64, i64,             # sparse_mode, pre, next, attn_mode
            ptr, i64p, i64p, cint,          # out
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_qkv_rms_norm_rope_cache",
        [
            ptr, i64p, i64p, cint, cint,    # qkv
            ptr, i64p, i64p, cint,          # q_gamma
            ptr, i64p, i64p, cint,          # k_gamma
            ptr, i64p, i64p, cint,          # cos
            ptr, i64p, i64p, cint,          # sin
            ptr, i64p, i64p, cint,          # index
            ptr, i64p, i64p, cint,          # q_out
            ptr, i64p, i64p, cint,          # k_cache
            ptr, i64p, i64p, cint,          # v_cache
            i64, i64, i64, i64, i64,        # q_size, k_size, v_size, nq, nkv
            ctypes.c_double,                # epsilon
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_kv_rms_norm_rope_cache_v2",
        [
            ptr, i64p, i64p, cint, cint,    # kv
            ptr, i64p, i64p, cint,          # gamma
            ptr, i64p, i64p, cint,          # cos
            ptr, i64p, i64p, cint,          # sin
            ptr, i64p, i64p, cint,          # index
            ptr, i64p, i64p, cint,          # k_cache
            ptr, i64p, i64p, cint,          # ckv_cache
            ctypes.c_double, cint,          # epsilon, is_output_kv
            ptr, i64p, i64p, cint,          # k_rope_out
            ptr, i64p, i64p, cint,          # ckv_out
            cint,                           # device
        ],
    )
    declare(
        "tp_npu_add_rms_norm_dynamic_quant_v2",
        [
            ptr, i64p, i64p, cint, cint,    # x1
            ptr, i64p, i64p, cint,          # x2
            ptr, i64p, i64p, cint,          # gamma
            ptr, i64p, i64p, cint,          # smooth (optional)
            ctypes.c_double,                # epsilon
            ptr, i64p, i64p, cint,          # y1_int8
            ptr, i64p, i64p, cint,          # x_out
            ptr, i64p, i64p, cint,          # scale1_f32
            cint,                           # device
        ],
    )
    declare("tp_npu_fused_last_error", [], cstr)
    return lib


def _check(code: int) -> None:
    if code >= 0:
        return
    msg = _bindings().tp_npu_hccl_last_error()
    raise RuntimeError(msg.decode("utf-8", errors="replace") if msg else "HCCL call failed")


def _check_fused(code: int) -> None:
    if code >= 0:
        return
    msg = _bindings().tp_npu_fused_last_error()
    raise RuntimeError(msg.decode("utf-8", errors="replace") if msg else "NPU MC2 op failed")


def _handle(tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _i64_array(vals: Sequence[int]):
    arr = (ctypes.c_int64 * len(vals))(*vals)
    return arr


def _dtype_code(tensor) -> int:
    name = str(tensor.dtype).rsplit(".", 1)[-1].lower()
    if name not in _DTYPE_CODES:
        raise TypeError(f"HCCL does not support {name} tensors")
    return _DTYPE_CODES[name]


def _tensor_args(tensor) -> tuple[Any, ...]:
    """Return ``(data handle, shape, stride, ndim)`` ctypes arguments."""
    return (
        _handle(tensor),
        _i64_array(tensor.shape),
        _i64_array(tensor.stride()),
        int(tensor.dim()),
    )


def _reduce_code(op) -> tuple[int, float | None]:
    raw = int(getattr(op, "value", op))
    if raw not in _REDUCTIONS:
        raise ValueError(f"HCCL does not support reduce op {op!r}")
    return _REDUCTIONS[raw]


class _HcclWork:
    """Async HCCL work backed by an NPU stream event (no device-wide stall)."""

    def __init__(
        self,
        device: int,
        done_event: int,
        pg_impl: _HcclProcessGroup | None = None,
        done=None,
        keep_alive: list[Any] | None = None,
        host_sync: bool = False,
    ) -> None:
        self._device = device
        self._event = int(done_event)
        self._pg_impl = pg_impl
        self._done = done
        self._keep_alive = keep_alive or []
        self._host_sync = host_sync
        self._waited = False

    def _release_event(self) -> None:
        ev = self._event
        if ev != 0:
            self._event = 0
            if self._pg_impl is not None:
                self._pg_impl._recycle_event(ev)
            else:
                try:
                    _library().tp_npu_event_destroy(ev)
                except Exception:
                    pass

    def _finish(self) -> None:
        if not self._waited:
            self._waited = True
            if self._done is not None:
                cb = self._done
                self._done = None
                cb()
            self._keep_alive.clear()

    def is_completed(self) -> bool:
        if self._waited:
            return True
        if self._event == 0:
            return True
        return bool(_library().tp_npu_event_query(self._event) != 0)

    def synchronize(self) -> None:
        """Block the host thread until this specific collective's event completes."""
        if self._event != 0:
            _library().tp_npu_event_synchronize(self._event)
        self._finish()

    def wait(self, timeout=None) -> bool:
        """Order the current NPU stream after this collective's event.

        Uses ``stream_wait_event`` for zero-stall compute-communication overlap
        on the NPU (and event-only synchronization for barriers), never calling
        ``aclrtSynchronizeDevice``.
        """
        lib = _library()
        if self._event != 0:
            cur_stream = int(lib.tp_npu_current_stream(self._device))
            lib.tp_npu_stream_wait_event(cur_stream, self._event, self._device)
            if self._host_sync:
                lib.tp_npu_event_synchronize(self._event)
        self._finish()
        return True

    def abort(self) -> None:
        raise RuntimeError("abort is unavailable for HCCL work")

    def __del__(self) -> None:
        self._release_event()


class _HcclProcessGroup:
    """Async collective provider for one ``hccl`` process group."""

    def __init__(self, pg: Any) -> None:
        self._pg = pg
        self._comm: ctypes.c_void_p | None = None
        self._comm_name: str | None = None
        self._device: int = 0
        self._comm_stream: int = 0
        self._pre_event: int = 0
        self._event_pool: list[int] = []
        self._barrier_buf = None

    def ensure(self) -> None:
        if self._comm is not None:
            return
        lib = _bindings()
        if lib.tp_npu_hccl_available() != 1:
            raise RuntimeError("HCCL library (libhccl.so) is not available on this host")
        rank = int(self._pg.rank())
        world = int(self._pg.size())
        from . import runtime

        self._device = int(runtime.current_device())
        info_bytes = int(lib.tp_npu_hccl_root_info_bytes())
        key = f"hccl_root_info:{getattr(self._pg, 'group_name', 'default')}"
        store = getattr(self._pg, "store", None)
        if store is None:
            from tensorplay.distributed import distributed_core as dc

            store = dc._current_store()
        if rank == 0:
            buf = (ctypes.c_char * info_bytes)()
            _check(lib.tp_npu_hccl_get_root_info(buf))
            raw = bytes(buf)
            store.set(key, raw.hex())
        else:
            val = store.get(key)
            if isinstance(val, (bytes, bytearray)):
                try:
                    raw = bytes.fromhex(val.decode("ascii"))
                except Exception:
                    raw = bytes(val)
            else:
                raw = bytes.fromhex(str(val))
        raw_buf = ctypes.create_string_buffer(raw, info_bytes)
        comm = ctypes.c_void_p()
        _check(lib.tp_npu_hccl_comm_init(rank, world, self._device, raw_buf, ctypes.byref(comm)))
        self._comm = comm
        self._comm_stream = int(lib.tp_npu_stream_create(self._device))
        self._pre_event = int(lib.tp_npu_event_create(0))

    def get_comm_name(self) -> str:
        """Return the HCCL domain identifier used by MC2 ops (aclnnMatmulAllReduce)."""
        self.ensure()
        if self._comm_name is None:
            buf = ctypes.create_string_buffer(128)
            _check(_bindings().tp_npu_hccl_get_comm_name(self._comm, buf, 128))
            self._comm_name = buf.value.decode("utf-8", errors="replace")
        return self._comm_name

    def _acquire_event(self) -> int:
        if self._event_pool:
            return self._event_pool.pop()
        return int(_library().tp_npu_event_create(0))

    def _recycle_event(self, ev: int) -> None:
        if self._comm is not None and len(self._event_pool) < 64:
            self._event_pool.append(ev)
        else:
            try:
                _library().tp_npu_event_destroy(ev)
            except Exception:
                pass

    def _begin_comm(self) -> int:
        """Order the dedicated comm stream after the caller's current stream.

        When the caller's current stream is actively capturing an ACLGraph,
        launch directly on the capturing stream so HCCL (with
        ``HCCL_OP_EXPANSION_MODE=AIV``) captures cleanly in one stream.
        """
        lib = _library()
        if lib.tp_npu_is_current_stream_capturing(self._device):
            lib.tp_npu_flush_launches(self._device)
            self._capturing_comm = True
            return int(lib.tp_npu_current_stream(self._device))
        self._capturing_comm = False
        # event_record flushes any pending async OpApi launches on the current stream.
        lib.tp_npu_event_record(self._pre_event, self._device)
        lib.tp_npu_stream_wait_event(self._comm_stream, self._pre_event, self._device)
        return self._comm_stream

    def _end_comm(
        self, done=None, keep_alive: list[Any] | None = None, host_sync: bool = False
    ) -> _HcclWork:
        """Record completion event on the comm stream and return async work handle."""
        if getattr(self, "_capturing_comm", False):
            self._capturing_comm = False
            if done is not None:
                done()
            return _HcclWork(
                self._device,
                0,
                pg_impl=self,
                done=None,
                keep_alive=keep_alive,
                host_sync=False,
            )
        lib = _library()
        done_ev = self._acquire_event()
        lib.tp_npu_event_record_on_stream(done_ev, self._device, self._comm_stream)
        return _HcclWork(
            self._device,
            done_ev,
            pg_impl=self,
            done=done,
            keep_alive=keep_alive,
            host_sync=host_sync,
        )

    def destroy(self) -> None:
        lib = _library()
        if self._comm_stream != 0:
            try:
                lib.tp_npu_stream_synchronize(self._comm_stream, self._device)
                lib.tp_npu_stream_destroy(self._comm_stream, self._device)
            except Exception:
                pass
            self._comm_stream = 0
        if self._pre_event != 0:
            try:
                lib.tp_npu_event_destroy(self._pre_event)
            except Exception:
                pass
            self._pre_event = 0
        while self._event_pool:
            ev = self._event_pool.pop()
            try:
                lib.tp_npu_event_destroy(ev)
            except Exception:
                pass
        if self._comm is not None:
            _bindings().tp_npu_hccl_comm_destroy(self._comm)
            self._comm = None
            self._comm_name = None

    def allreduce(self, tensors: List[Any], op: Any, timeout_ms: int = 0):
        self.ensure()
        code, scale = _reduce_code(op)
        world = int(self._pg.size())
        lib = _bindings()
        flats: list[tuple[Any, Any]] = []
        keep: list[Any] = []
        for tensor in tensors:
            flat = tensor if tensor.is_contiguous() else tensor.contiguous()
            flats.append((tensor, flat))
            keep.append(tensor)
            if flat is not tensor:
                keep.append(flat)
        comm_stream = self._begin_comm()
        for _, flat in flats:
            _check(
                lib.tp_npu_hccl_all_reduce_stream(
                    _handle(flat), _handle(flat), int(flat.numel()),
                    _dtype_code(flat), code, self._device, self._comm, comm_stream,
                )
            )

        def _post() -> None:
            for tensor, flat in flats:
                if scale is None and world > 1:
                    flat.div_(float(world))
                if flat.data_ptr() != tensor.data_ptr():
                    tensor.copy_(flat)

        need_post = (scale is None and world > 1) or any(
            f.data_ptr() != t.data_ptr() for t, f in flats
        )
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def allreduce_coalesced(self, tensors: List[Any], op: Any, timeout_ms: int = 0):
        return self.allreduce(tensors, op, timeout_ms)

    def broadcast(self, tensors: List[Any], root: int, root_tensor: int = 0, timeout_ms: int = 0):
        self.ensure()
        lib = _bindings()
        flats: list[tuple[Any, Any]] = []
        keep: list[Any] = []
        for tensor in tensors:
            flat = tensor if tensor.is_contiguous() else tensor.contiguous()
            flats.append((tensor, flat))
            keep.append(tensor)
            if flat is not tensor:
                keep.append(flat)
        comm_stream = self._begin_comm()
        for _, flat in flats:
            _check(
                lib.tp_npu_hccl_broadcast_stream(
                    _handle(flat), int(flat.numel()),
                    _dtype_code(flat), int(root), self._device, self._comm, comm_stream,
                )
            )

        def _post() -> None:
            for tensor, flat in flats:
                if flat.data_ptr() != tensor.data_ptr():
                    tensor.copy_(flat)

        need_post = any(f.data_ptr() != t.data_ptr() for t, f in flats)
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def reduce(
        self, tensors: List[Any], root: int, op: Any, root_tensor: int = 0, timeout_ms: int = 0
    ):
        self.ensure()
        code, scale = _reduce_code(op)
        world = int(self._pg.size())
        is_root = int(self._pg.rank()) == int(root)
        lib = _bindings()
        flats: list[tuple[Any, Any]] = []
        keep: list[Any] = []
        for tensor in tensors:
            flat = tensor if tensor.is_contiguous() else tensor.contiguous()
            flats.append((tensor, flat))
            keep.append(tensor)
            if flat is not tensor:
                keep.append(flat)
        comm_stream = self._begin_comm()
        for _, flat in flats:
            _check(
                lib.tp_npu_hccl_reduce_stream(
                    _handle(flat), _handle(flat), int(flat.numel()),
                    _dtype_code(flat), code, int(root), self._device, self._comm, comm_stream,
                )
            )

        def _post() -> None:
            for tensor, flat in flats:
                if scale is None and world > 1 and is_root:
                    flat.div_(float(world))
                if flat.data_ptr() != tensor.data_ptr():
                    tensor.copy_(flat)

        need_post = (scale is None and world > 1 and is_root) or any(
            f.data_ptr() != t.data_ptr() for t, f in flats
        )
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def all_gather_single(self, output_tensor: Any, input_tensor: Any, timeout_ms: int = 0):
        """Zero-copy single-tensor AllGather (used by ``dist.all_gather_into_tensor``)."""
        self.ensure()
        lib = _bindings()
        flat_in = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
        flat_out = output_tensor if output_tensor.is_contiguous() else output_tensor.contiguous()
        keep = [output_tensor, input_tensor, flat_in, flat_out]
        comm_stream = self._begin_comm()
        _check(
            lib.tp_npu_hccl_all_gather_stream(
                _handle(flat_in), _handle(flat_out), int(flat_in.numel()),
                _dtype_code(flat_in), self._device, self._comm, comm_stream,
            )
        )

        def _post() -> None:
            if flat_out.data_ptr() != output_tensor.data_ptr():
                output_tensor.copy_(flat_out)

        need_post = flat_out.data_ptr() != output_tensor.data_ptr()
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def all_gather_single_coalesced(
        self, output_tensors: List[Any], input_tensors: List[Any], timeout_ms: int = 0
    ):
        self.ensure()
        lib = _bindings()
        pairs: list[tuple[Any, Any, Any]] = []
        keep: list[Any] = []
        for out_t, in_t in zip(output_tensors, input_tensors):
            fi = in_t if in_t.is_contiguous() else in_t.contiguous()
            fo = out_t if out_t.is_contiguous() else out_t.contiguous()
            pairs.append((out_t, fi, fo))
            keep.extend((out_t, in_t, fi, fo))
        comm_stream = self._begin_comm()
        for _, fi, fo in pairs:
            _check(
                lib.tp_npu_hccl_all_gather_stream(
                    _handle(fi), _handle(fo), int(fi.numel()),
                    _dtype_code(fi), self._device, self._comm, comm_stream,
                )
            )

        def _post() -> None:
            for out_t, _, fo in pairs:
                if fo.data_ptr() != out_t.data_ptr():
                    out_t.copy_(fo)

        need_post = any(fo.data_ptr() != out_t.data_ptr() for out_t, _, fo in pairs)
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def allgather(
        self, output_lists: List[List[Any]], input_tensors: List[Any], timeout_ms: int = 0
    ):
        import tensorplay as tp

        self.ensure()
        world = int(self._pg.size())
        lib = _bindings()
        staged: list[tuple[List[Any], Any, int]] = []
        keep: list[Any] = []
        for outputs, inp in zip(output_lists, input_tensors):
            flat_in = inp.contiguous().reshape(-1)
            chunk = int(flat_in.numel())
            gathered = tp.empty((world * chunk,), dtype=inp.dtype, device=inp.device)
            staged.append((outputs, gathered, chunk))
            keep.extend((inp, flat_in, gathered, *outputs))
        comm_stream = self._begin_comm()
        for (outputs, gathered, chunk), inp in zip(staged, input_tensors):
            flat_in = inp.contiguous().reshape(-1)
            keep.append(flat_in)
            _check(
                lib.tp_npu_hccl_all_gather_stream(
                    _handle(flat_in), _handle(gathered), chunk,
                    _dtype_code(flat_in), self._device, self._comm, comm_stream,
                )
            )

        def _post() -> None:
            for outputs, gathered, chunk in staged:
                for r, out in enumerate(outputs):
                    out.copy_(gathered[r * chunk : (r + 1) * chunk].reshape(out.shape))

        return self._end_comm(done=_post, keep_alive=keep)

    def allgather_coalesced(
        self, output_lists: List[List[Any]], input_tensors: List[Any], timeout_ms: int = 0
    ):
        # distributed_core passes output_lists shaped [world][num_tensors]; transpose
        # to [num_tensors][world] for allgather.
        world = int(self._pg.size())
        if len(output_lists) == world and len(input_tensors) != world:
            per_tensor = [
                [output_lists[r][i] for r in range(world)]
                for i in range(len(input_tensors))
            ]
            return self.allgather(per_tensor, input_tensors, timeout_ms)
        return self.allgather(output_lists, input_tensors, timeout_ms)

    def reduce_scatter_single(
        self, output_tensor: Any, input_tensor: Any, op: Any, timeout_ms: int = 0
    ):
        """Zero-copy single-tensor ReduceScatter (used by ``dist.reduce_scatter_tensor``)."""
        self.ensure()
        code, scale = _reduce_code(op)
        world = int(self._pg.size())
        lib = _bindings()
        flat_in = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
        flat_out = output_tensor if output_tensor.is_contiguous() else output_tensor.contiguous()
        keep = [output_tensor, input_tensor, flat_in, flat_out]
        comm_stream = self._begin_comm()
        _check(
            lib.tp_npu_hccl_reduce_scatter_stream(
                _handle(flat_in), _handle(flat_out), int(flat_out.numel()),
                _dtype_code(flat_out), code, self._device, self._comm, comm_stream,
            )
        )

        def _post() -> None:
            if scale is None and world > 1:
                flat_out.div_(float(world))
            if flat_out.data_ptr() != output_tensor.data_ptr():
                output_tensor.copy_(flat_out)

        need_post = (scale is None and world > 1) or (
            flat_out.data_ptr() != output_tensor.data_ptr()
        )
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def reduce_scatter_single_coalesced(
        self, output_tensors: List[Any], input_tensors: List[Any], op: Any, timeout_ms: int = 0
    ):
        self.ensure()
        code, scale = _reduce_code(op)
        world = int(self._pg.size())
        lib = _bindings()
        pairs: list[tuple[Any, Any, Any]] = []
        keep: list[Any] = []
        for out_t, in_t in zip(output_tensors, input_tensors):
            fi = in_t if in_t.is_contiguous() else in_t.contiguous()
            fo = out_t if out_t.is_contiguous() else out_t.contiguous()
            pairs.append((out_t, fi, fo))
            keep.extend((out_t, in_t, fi, fo))
        comm_stream = self._begin_comm()
        for _, fi, fo in pairs:
            _check(
                lib.tp_npu_hccl_reduce_scatter_stream(
                    _handle(fi), _handle(fo), int(fo.numel()),
                    _dtype_code(fo), code, self._device, self._comm, comm_stream,
                )
            )

        def _post() -> None:
            for out_t, _, fo in pairs:
                if scale is None and world > 1:
                    fo.div_(float(world))
                if fo.data_ptr() != out_t.data_ptr():
                    out_t.copy_(fo)

        need_post = (scale is None and world > 1) or any(
            fo.data_ptr() != out_t.data_ptr() for out_t, _, fo in pairs
        )
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def reduce_scatter(
        self, output_tensors: List[Any], input_lists: List[List[Any]], op: Any, timeout_ms: int = 0
    ):
        import tensorplay as tp

        self.ensure()
        code, scale = _reduce_code(op)
        world = int(self._pg.size())
        lib = _bindings()
        staged: list[tuple[Any, Any, Any]] = []
        keep: list[Any] = []
        for out, inputs in zip(output_tensors, input_lists):
            packed = tp.cat([t.contiguous().reshape(-1) for t in inputs], dim=0)
            flat_out = out.contiguous().reshape(-1)
            staged.append((out, packed, flat_out))
            keep.extend((out, packed, flat_out, *inputs))
        comm_stream = self._begin_comm()
        for _, packed, flat_out in staged:
            _check(
                lib.tp_npu_hccl_reduce_scatter_stream(
                    _handle(packed), _handle(flat_out), int(flat_out.numel()),
                    _dtype_code(flat_out), code, self._device, self._comm, comm_stream,
                )
            )

        def _post() -> None:
            for out, _, flat_out in staged:
                if scale is None and world > 1:
                    flat_out.div_(float(world))
                if flat_out.data_ptr() != out.data_ptr():
                    out.copy_(flat_out.reshape(out.shape))

        need_post = (scale is None and world > 1) or any(
            fo.data_ptr() != out.data_ptr() for out, _, fo in staged
        )
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def all_to_all_single(
        self,
        output: Any,
        inp: Any,
        output_split_sizes: Optional[List[int]] = None,
        input_split_sizes: Optional[List[int]] = None,
        timeout_ms: int = 0,
    ):
        """All-to-all on a single input/output tensor (equal or unequal splits)."""
        self.ensure()
        world = int(self._pg.size())
        lib = _bindings()
        flat_in = inp if inp.is_contiguous() else inp.contiguous()
        flat_out = output if output.is_contiguous() else output.contiguous()
        keep = [output, inp, flat_in, flat_out]

        has_splits = bool(output_split_sizes) or bool(input_split_sizes)
        comm_stream = self._begin_comm()
        if not has_splits:
            per_rank = int(flat_in.numel()) // world
            _check(
                lib.tp_npu_hccl_all_to_all_stream(
                    _handle(flat_in), _handle(flat_out), per_rank,
                    _dtype_code(flat_in), self._device, self._comm, comm_stream,
                )
            )
        else:
            in_splits = list(input_split_sizes or [])
            out_splits = list(output_split_sizes or [])
            if not in_splits:
                in_splits = [int(flat_in.shape[0]) // world] * world
            if not out_splits:
                out_splits = [int(flat_out.shape[0]) // world] * world
            in_row = int(flat_in.numel()) // max(1, int(flat_in.shape[0]))
            out_row = int(flat_out.numel()) // max(1, int(flat_out.shape[0]))
            s_counts = [int(s) * in_row for s in in_splits]
            r_counts = [int(s) * out_row for s in out_splits]
            s_displs = []
            acc = 0
            for c in s_counts:
                s_displs.append(acc)
                acc += c
            r_displs = []
            acc = 0
            for c in r_counts:
                r_displs.append(acc)
                acc += c
            sc_arr = (ctypes.c_uint64 * world)(*s_counts)
            sd_arr = (ctypes.c_uint64 * world)(*s_displs)
            rc_arr = (ctypes.c_uint64 * world)(*r_counts)
            rd_arr = (ctypes.c_uint64 * world)(*r_displs)
            _check(
                lib.tp_npu_hccl_all_to_all_v_stream(
                    _handle(flat_in), sc_arr, sd_arr,
                    _handle(flat_out), rc_arr, rd_arr,
                    _dtype_code(flat_in), self._device, self._comm, comm_stream,
                )
            )

        def _post() -> None:
            if flat_out.data_ptr() != output.data_ptr():
                output.copy_(flat_out)

        need_post = flat_out.data_ptr() != output.data_ptr()
        return self._end_comm(done=_post if need_post else None, keep_alive=keep)

    def alltoall_base(
        self, output: Any, inp: Any, output_split_sizes=None, input_split_sizes=None
    ):
        return self.all_to_all_single(output, inp, output_split_sizes, input_split_sizes)

    def alltoall(self, output_tensors: List[Any], input_tensors: List[Any], timeout_ms: int = 0):
        import tensorplay as tp

        self.ensure()
        in_splits = [int(t.numel()) for t in input_tensors]
        out_splits = [int(t.numel()) for t in output_tensors]
        flat_in = tp.cat([t.contiguous().reshape(-1) for t in input_tensors], dim=0)
        flat_out = tp.empty((sum(out_splits),), dtype=flat_in.dtype, device=flat_in.device)
        work = self.all_to_all_single(flat_out, flat_in, out_splits, in_splits, timeout_ms)

        prev_done = work._done

        def _scatter_back() -> None:
            if prev_done is not None:
                prev_done()
            offset = 0
            for out_t, cnt in zip(output_tensors, out_splits):
                out_t.copy_(flat_out[offset : offset + cnt].reshape(out_t.shape))
                offset += cnt

        work._done = _scatter_back
        work._keep_alive.extend((*output_tensors, *input_tensors, flat_in, flat_out))
        return work

    def send(self, tensors: List[Any], dst: int, tag: int = 0):
        self.ensure()
        lib = _bindings()
        tensor = tensors[0]
        flat = tensor if tensor.is_contiguous() else tensor.contiguous()
        comm_stream = self._begin_comm()
        _check(
            lib.tp_npu_hccl_send_stream(
                _handle(flat), int(flat.numel()), _dtype_code(flat),
                int(dst), self._device, self._comm, comm_stream,
            )
        )
        return self._end_comm(keep_alive=[tensor, flat])

    def recv(self, tensors: List[Any], src: int, tag: int = 0):
        self.ensure()
        lib = _bindings()
        tensor = tensors[0]
        flat = tensor if tensor.is_contiguous() else tensor.contiguous()
        comm_stream = self._begin_comm()
        _check(
            lib.tp_npu_hccl_recv_stream(
                _handle(flat), int(flat.numel()), _dtype_code(flat),
                int(src), self._device, self._comm, comm_stream,
            )
        )

        def _post() -> None:
            if flat.data_ptr() != tensor.data_ptr():
                tensor.copy_(flat)

        need_post = flat.data_ptr() != tensor.data_ptr()
        return self._end_comm(done=_post if need_post else None, keep_alive=[tensor, flat])

    def barrier(self, timeout_ms: int = 0):
        import tensorplay as tp

        self.ensure()
        lib = _bindings()
        comm_stream = self._begin_comm()
        if lib.tp_npu_hccl_has_barrier() == 1:
            _check(lib.tp_npu_hccl_barrier_stream(self._device, self._comm, comm_stream))
        else:
            if self._barrier_buf is None:
                self._barrier_buf = tp.zeros((1,), dtype=tp.float32, device=f"npu:{self._device}")
            _check(
                lib.tp_npu_hccl_all_reduce_stream(
                    _handle(self._barrier_buf), _handle(self._barrier_buf), 1,
                    _DTYPE_CODES["float32"], _SUM_CODE, self._device, self._comm, comm_stream,
                )
            )
        return self._end_comm(host_sync=True)

    def monitored_barrier(self, timeout_ms: int = 0, wait_all_ranks: bool = False):
        self.barrier(timeout_ms).wait()


# -- High-level convenience wrappers & MC2 MatmulAllReduce -------------------

def _resolve_hccl_pg(group=None) -> _HcclProcessGroup:
    from tensorplay.distributed import distributed_core as dc

    pg = dc._resolve_group(group)
    impl = dc._cpu_pg(pg)
    if not isinstance(impl, _HcclProcessGroup):
        raise RuntimeError(f"Expected an HCCL process group, got {type(impl).__name__}")
    impl.ensure()
    return impl


def get_comm_name(group=None) -> str:
    """Return the CANN HCCL communicator domain name for ``group``."""
    return _resolve_hccl_pg(group).get_comm_name()


def all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op: bool = False):
    """Gather ``input_tensor`` from every rank into contiguous ``output_tensor``."""
    import tensorplay.distributed as dist

    return dist.all_gather_into_tensor(output_tensor, input_tensor, group=group, async_op=async_op)


def reduce_scatter_tensor(output_tensor, input_tensor, op=0, group=None, async_op: bool = False):
    """Reduce ``input_tensor`` across ranks and scatter equal chunks into ``output_tensor``."""
    import tensorplay.distributed as dist

    return dist.reduce_scatter_tensor(
        output_tensor, input_tensor, op=op, group=group, async_op=async_op
    )


def all_to_all_single(
    output,
    input,
    output_split_sizes=None,
    input_split_sizes=None,
    group=None,
    async_op: bool = False,
):
    """All-to-all split/scatter on a single NPU tensor via native HCCL."""
    import tensorplay.distributed as dist

    return dist.all_to_all_single(
        output,
        input,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
        async_op=async_op,
    )


def barrier(group=None, async_op: bool = False):
    """Synchronize all ranks in ``group`` via native ``HcclBarrier``."""
    import tensorplay.distributed as dist

    return dist.barrier(group=group, async_op=async_op)


def matmul_all_reduce(
    x1,
    x2,
    bias=None,
    group=None,
    reduce_op: str = "sum",
    comm_turn: int = 0,
    stream_mode: int = 1,
):
    """Fused MC2 ``MatMul + AllReduce`` via CANN 9.2 ``aclnnMatmulAllReduce``.

    Overlaps Cube GEMM tiles with HCCS AllReduce communication on Ascend A3
    (supports ``float16`` and ``bfloat16``).  Falls back to ``mm + all_reduce``
    when the dtype or hardware does not support MC2.
    """
    import tensorplay as tp
    import tensorplay.distributed as dist

    global _MC2_MM_AR_UNSUPPORTED
    pg_impl = _resolve_hccl_pg(group)
    lib = _bindings()
    x1_c = x1 if x1.is_contiguous() else x1.contiguous()
    x2_c = x2 if x2.is_contiguous() else x2.contiguous()
    dt_code = _dtype_code(x1_c)
    out_shape = tuple(x1_c.shape[:-1]) + (int(x2_c.shape[-1]),)

    # CANN aclnnMatmulAllReduce supports FP16 (5) and BF16 (7) with 2D/3D x1 and 2D x2.
    can_mc2 = (
        not _MC2_MM_AR_UNSUPPORTED
        and lib.tp_npu_matmul_all_reduce_available() == 1
        and dt_code in (5, 7)
        and x2_c.dim() == 2
        and x1_c.dim() in (2, 3)
        and x1_c.shape[-1] == x2_c.shape[0]
        and _dtype_code(x2_c) == dt_code
    )
    if can_mc2:
        comm_name = pg_impl.get_comm_name()
        out = tp.empty(out_shape, dtype=x1_c.dtype, device=x1_c.device)
        b_c = None
        if bias is not None:
            b_c = bias if bias.is_contiguous() else bias.contiguous()
        x1_s = _i64_array(x1_c.shape)
        x1_st = _i64_array(x1_c.stride())
        x2_s = _i64_array(x2_c.shape)
        x2_st = _i64_array(x2_c.stride())
        o_s = _i64_array(out.shape)
        o_st = _i64_array(out.stride())
        b_ptr = _handle(b_c) if b_c is not None else ctypes.c_void_p(0)
        b_s = _i64_array(b_c.shape) if b_c is not None else None
        b_st = _i64_array(b_c.stride()) if b_c is not None else None
        b_nd = int(b_c.dim()) if b_c is not None else 0
        rc = lib.tp_npu_matmul_all_reduce(
            _handle(x1_c), x1_s, x1_st, int(x1_c.dim()), dt_code,
            _handle(x2_c), x2_s, x2_st, int(x2_c.dim()),
            b_ptr, b_s, b_st, b_nd,
            _handle(out), o_s, o_st, int(out.dim()),
            comm_name.encode("utf-8"),
            reduce_op.encode("utf-8"),
            int(comm_turn),
            int(stream_mode),
            int(pg_impl._device),
        )
        if rc == 0:
            return out
        err = lib.tp_npu_fused_last_error()
        if err and (b"EZ1009" in err or b"SoC version" in err):
            _MC2_MM_AR_UNSUPPORTED = True

    # Fallback: native matmul (+ bias) followed by async HCCL all_reduce.
    out = x1_c.matmul(x2_c)
    if bias is not None:
        out = out + bias
    op_map = {
        "sum": dist.ReduceOp.SUM,
        "prod": dist.ReduceOp.PRODUCT,
        "min": dist.ReduceOp.MIN,
        "max": dist.ReduceOp.MAX,
    }
    dist.all_reduce(out, op=op_map.get(reduce_op.lower(), dist.ReduceOp.SUM), group=group)
    return out


def matmul_reduce_scatter(
    x1,
    x2,
    bias=None,
    group=None,
    reduce_op: str = "sum",
    comm_turn: int = 0,
    stream_mode: int = 1,
):
    """Fused MC2 ``MatMul + ReduceScatter`` via CANN 9.2 ``aclnnMatmulReduceScatter``.

    Native Ascend A3 (``ascend910_93``) MC2 compute-communication overlap for
    Sequence Parallelism / Tensor Parallelism (``x1: [M, K]``, ``x2: [K, N]``
    -> ``[M // world_size, N]`` in ``float16`` or ``bfloat16``).
    """
    import tensorplay as tp
    import tensorplay.distributed as dist

    global _MC2_MM_RS_UNSUPPORTED
    pg_impl = _resolve_hccl_pg(group)
    world = int(pg_impl._pg.size())
    lib = _bindings()
    x1_c = x1 if x1.is_contiguous() else x1.contiguous()
    x2_c = x2 if x2.is_contiguous() else x2.contiguous()
    dt_code = _dtype_code(x1_c)
    if x1_c.shape[0] % world != 0:
        raise ValueError(
            f"matmul_reduce_scatter requires M ({x1_c.shape[0]}) divisible by world_size ({world})"
        )
    out_shape = (int(x1_c.shape[0]) // world,) + tuple(x1_c.shape[1:-1]) + (int(x2_c.shape[-1]),)

    can_mc2 = (
        not _MC2_MM_RS_UNSUPPORTED
        and lib.tp_npu_matmul_reduce_scatter_available() == 1
        and dt_code in (5, 7)
        and x1_c.dim() == 2
        and x2_c.dim() == 2
        and x1_c.shape[-1] == x2_c.shape[0]
        and _dtype_code(x2_c) == dt_code
    )
    if can_mc2:
        comm_name = pg_impl.get_comm_name()
        out = tp.empty(out_shape, dtype=x1_c.dtype, device=x1_c.device)
        b_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
        rc = lib.tp_npu_matmul_reduce_scatter(
            _handle(x1_c), _i64_array(x1_c.shape), _i64_array(x1_c.stride()), 2, dt_code,
            _handle(x2_c), _i64_array(x2_c.shape), _i64_array(x2_c.stride()), 2,
            _handle(b_c) if b_c is not None else ctypes.c_void_p(0),
            _i64_array(b_c.shape) if b_c is not None else None,
            _i64_array(b_c.stride()) if b_c is not None else None,
            int(b_c.dim()) if b_c is not None else 0,
            _handle(out), _i64_array(out.shape), _i64_array(out.stride()), 2,
            comm_name.encode("utf-8"),
            reduce_op.encode("utf-8"),
            int(comm_turn),
            int(stream_mode),
            int(pg_impl._device),
        )
        if rc == 0:
            return out
        err = lib.tp_npu_fused_last_error()
        if err and (b"EZ1009" in err or b"SoC version" in err):
            _MC2_MM_RS_UNSUPPORTED = True

    full = x1_c.matmul(x2_c)
    if bias is not None:
        full = full + bias
    out = tp.empty(out_shape, dtype=x1_c.dtype, device=x1_c.device)
    op_map = {
        "sum": dist.ReduceOp.SUM,
        "prod": dist.ReduceOp.PRODUCT,
        "min": dist.ReduceOp.MIN,
        "max": dist.ReduceOp.MAX,
    }
    reduce_scatter_tensor(
        out, full, op=op_map.get(reduce_op.lower(), dist.ReduceOp.SUM), group=group
    )
    return out


def all_gather_matmul(
    x1,
    x2,
    bias=None,
    group=None,
    gather_index: int = 0,
    gather_output: bool = True,
    comm_turn: int = 0,
    stream_mode: int = 1,
):
    """Fused MC2 ``AllGather + MatMul`` via CANN 9.2 ``aclnnAllGatherMatmul``.

    Native Ascend A3 (``ascend910_93``) MC2 compute-communication overlap for
    Sequence Parallelism / Tensor Parallelism. When ``gather_index == 0``,
    gathers ``x1: [M_local, K]`` across ranks to ``[M_local * world_size, K]``
    and multiplies by ``x2: [K, N]``, returning ``(output, gather_out)``.
    """
    import tensorplay as tp

    global _MC2_AG_MM_UNSUPPORTED
    pg_impl = _resolve_hccl_pg(group)
    world = int(pg_impl._pg.size())
    lib = _bindings()
    x1_c = x1 if x1.is_contiguous() else x1.contiguous()
    x2_c = x2 if x2.is_contiguous() else x2.contiguous()
    dt_code = _dtype_code(x1_c)

    if gather_index == 0:
        gather_shape = (int(x1_c.shape[0]) * world, int(x1_c.shape[1]))
        out_shape = (int(x1_c.shape[0]) * world, int(x2_c.shape[1]))
    else:
        gather_shape = (int(x2_c.shape[0]) * world, int(x2_c.shape[1]))
        out_shape = (int(x1_c.shape[0]), int(x2_c.shape[1]))

    can_mc2 = (
        not _MC2_AG_MM_UNSUPPORTED
        and lib.tp_npu_all_gather_matmul_available() == 1
        and dt_code in (5, 7)
        and x1_c.dim() == 2
        and x2_c.dim() == 2
        and _dtype_code(x2_c) == dt_code
    )
    if can_mc2:
        comm_name = pg_impl.get_comm_name()
        out = tp.empty(out_shape, dtype=x1_c.dtype, device=x1_c.device)
        g_out = (
            tp.empty(gather_shape, dtype=x1_c.dtype, device=x1_c.device)
            if gather_output
            else None
        )
        b_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
        rc = lib.tp_npu_all_gather_matmul(
            _handle(x1_c), _i64_array(x1_c.shape), _i64_array(x1_c.stride()), 2, dt_code,
            _handle(x2_c), _i64_array(x2_c.shape), _i64_array(x2_c.stride()), 2,
            _handle(b_c) if b_c is not None else ctypes.c_void_p(0),
            _i64_array(b_c.shape) if b_c is not None else None,
            _i64_array(b_c.stride()) if b_c is not None else None,
            int(b_c.dim()) if b_c is not None else 0,
            _handle(out), _i64_array(out.shape), _i64_array(out.stride()), 2,
            _handle(g_out) if g_out is not None else ctypes.c_void_p(0),
            _i64_array(g_out.shape) if g_out is not None else None,
            _i64_array(g_out.stride()) if g_out is not None else None,
            int(g_out.dim()) if g_out is not None else 0,
            comm_name.encode("utf-8"),
            int(gather_index),
            int(comm_turn),
            int(stream_mode),
            int(pg_impl._device),
        )
        if rc == 0:
            return out, g_out
        err = lib.tp_npu_fused_last_error()
        if err and (b"EZ1009" in err or b"SoC version" in err):
            _MC2_AG_MM_UNSUPPORTED = True

    g_out = tp.empty(gather_shape, dtype=x1_c.dtype, device=x1_c.device)
    if gather_index == 0:
        all_gather_into_tensor(g_out, x1_c, group=group)
        out = g_out.matmul(x2_c)
    else:
        all_gather_into_tensor(g_out, x2_c, group=group)
        out = x1_c.matmul(g_out)
    if bias is not None:
        out = out + bias
    return out, (g_out if gather_output else None)


def is_available() -> bool:
    """Whether the HCCL backend can be used on this host."""
    try:
        from . import is_loaded, runtime

        return (
            is_loaded()
            and runtime.device_count() > 0
            and _bindings().tp_npu_hccl_available() == 1
        )
    except Exception:
        return False


def create_process_group(pg):
    """Device-backend factory: the collective provider for ``pg``."""
    impl = _HcclProcessGroup(pg)
    impl.ensure()
    return impl


def _register_frontier_ops() -> None:
    """Register CANN 9.2 fused & quantized custom ops under ``tp.ops.npu.*``."""
    import tensorplay as tp

    from . import library

    if library.has_op("npu::quant_matmul"):
        return

    def _dev_idx(tensor) -> int:
        idx = getattr(tensor.device, "index", None)
        if idx is not None and int(idx) >= 0:
            return int(idx)
        from . import runtime

        return int(runtime.current_device())

    @library.npu_op("npu::add_rms_norm", mutates_args=())
    def _add_rms_norm(
        x1: tp.Tensor, x2: tp.Tensor, gamma: tp.Tensor, epsilon: float = 1e-6
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
        x1c = x1 if x1.is_contiguous() else x1.contiguous()
        x2c = x2 if x2.is_contiguous() else x2.contiguous()
        gc = gamma if gamma.is_contiguous() else gamma.contiguous()
        dev = _dev_idx(x1c)
        dt_code = _dtype_code(x1c)
        y = tp.empty_like(x1c)
        rstd_shape = tuple(x1c.shape[: x1c.dim() - gc.dim()]) + (1,) * gc.dim()
        rstd = tp.empty(rstd_shape, dtype=tp.float32, device=x1c.device)
        xout = tp.empty_like(x1c)
        _check_fused(
            _bindings().tp_npu_add_rms_norm(
                _handle(x1c), _i64_array(x1c.shape), _i64_array(x1c.stride()), x1c.dim(), dt_code,
                _handle(x2c), _i64_array(x2c.shape), _i64_array(x2c.stride()), x2c.dim(),
                _handle(gc), _i64_array(gc.shape), _i64_array(gc.stride()), gc.dim(),
                float(epsilon),
                _handle(y), _i64_array(y.shape), _i64_array(y.stride()), y.dim(),
                _handle(rstd), _i64_array(rstd.shape), _i64_array(rstd.stride()), rstd.dim(),
                _handle(xout), _i64_array(xout.shape), _i64_array(xout.stride()), xout.dim(),
                dev,
            )
        )
        return y, rstd, xout

    @library.npu_op("npu::add_layer_norm", mutates_args=())
    def _add_layer_norm(
        x1: tp.Tensor,
        x2: tp.Tensor,
        gamma: tp.Tensor,
        beta: tp.Tensor,
        epsilon: float = 1e-5,
    ) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor, tp.Tensor]:
        x1c = x1 if x1.is_contiguous() else x1.contiguous()
        x2c = x2 if x2.is_contiguous() else x2.contiguous()
        gc = gamma if gamma.is_contiguous() else gamma.contiguous()
        bc = beta if beta.is_contiguous() else beta.contiguous()
        dev = _dev_idx(x1c)
        dt_code = _dtype_code(x1c)
        y = tp.empty_like(x1c)
        stat_shape = tuple(x1c.shape[: x1c.dim() - gc.dim()]) + (1,)
        mean = tp.empty(stat_shape, dtype=tp.float32, device=x1c.device)
        rstd = tp.empty(stat_shape, dtype=tp.float32, device=x1c.device)
        xout = tp.empty_like(x1c)
        _check_fused(
            _bindings().tp_npu_add_layer_norm(
                _handle(x1c), _i64_array(x1c.shape), _i64_array(x1c.stride()), x1c.dim(), dt_code,
                _handle(x2c), _i64_array(x2c.shape), _i64_array(x2c.stride()), x2c.dim(),
                _handle(gc), _i64_array(gc.shape), _i64_array(gc.stride()), gc.dim(),
                _handle(bc), _i64_array(bc.shape), _i64_array(bc.stride()), bc.dim(),
                float(epsilon), 1,
                _handle(y), _i64_array(y.shape), _i64_array(y.stride()), y.dim(),
                _handle(mean), _i64_array(mean.shape), _i64_array(mean.stride()), mean.dim(),
                _handle(rstd), _i64_array(rstd.shape), _i64_array(rstd.stride()), rstd.dim(),
                _handle(xout), _i64_array(xout.shape), _i64_array(xout.stride()), xout.dim(),
                dev,
            )
        )
        return y, mean, rstd, xout

    @library.npu_op("npu::dynamic_quant", mutates_args=())
    def _dynamic_quant(
        x: tp.Tensor, smooth_scales: Optional[tp.Tensor] = None
    ) -> tuple[tp.Tensor, tp.Tensor]:
        xc = x if x.is_contiguous() else x.contiguous()
        dev = _dev_idx(xc)
        y = tp.empty(xc.shape, dtype=tp.int8, device=xc.device)
        scale_shape = tuple(xc.shape[:-1]) if xc.dim() > 1 else (1,)
        scale = tp.empty(scale_shape, dtype=tp.float32, device=xc.device)
        sm = smooth_scales.contiguous() if smooth_scales is not None else None
        _check_fused(
            _bindings().tp_npu_dynamic_quant(
                _handle(xc), _i64_array(xc.shape), _i64_array(xc.stride()), xc.dim(),
                _dtype_code(xc),
                _handle(sm) if sm is not None else ctypes.c_void_p(0),
                _i64_array(sm.shape) if sm is not None else None,
                _i64_array(sm.stride()) if sm is not None else None,
                sm.dim() if sm is not None else 0,
                _handle(y), _i64_array(y.shape), _i64_array(y.stride()), y.dim(),
                _DTYPE_CODES["int8"],
                _handle(scale), _i64_array(scale.shape), _i64_array(scale.stride()), scale.dim(),
                ctypes.c_void_p(0), None, None, 0,
                dev,
            )
        )
        return y, scale

    @library.npu_op("npu::quant_matmul", mutates_args=())
    def _quant_matmul(
        x1: tp.Tensor,
        x2: tp.Tensor,
        scale: tp.Tensor,
        pertoken_scale: Optional[tp.Tensor] = None,
        bias: Optional[tp.Tensor] = None,
    ) -> tp.Tensor:
        x1c = x1 if x1.is_contiguous() else x1.contiguous()
        x2c = x2 if x2.is_contiguous() else x2.contiguous()
        sc = scale if scale.is_contiguous() else scale.contiguous()
        pts = pertoken_scale.contiguous() if pertoken_scale is not None else None
        bc = bias.contiguous() if bias is not None else None
        dev = _dev_idx(x1c)
        out_shape = tuple(x1c.shape[:-1]) + (int(x2c.shape[-1]),)
        # aclnnQuantMatmulV5 natively outputs bfloat16 directly with float32/bf16 scales.
        out_dt = tp.bfloat16 if _dtype_code(sc) in (6, 7) else tp.float16
        out = tp.empty(out_shape, dtype=out_dt, device=x1c.device)
        _check_fused(
            _bindings().tp_npu_quant_matmul(
                _handle(x1c), _i64_array(x1c.shape), _i64_array(x1c.stride()), x1c.dim(),
                _dtype_code(x1c),
                _handle(x2c), _i64_array(x2c.shape), _i64_array(x2c.stride()), x2c.dim(),
                _dtype_code(x2c),
                _handle(sc), _i64_array(sc.shape), _i64_array(sc.stride()), sc.dim(),
                _dtype_code(sc),
                _handle(pts) if pts is not None else ctypes.c_void_p(0),
                _i64_array(pts.shape) if pts is not None else None,
                _i64_array(pts.stride()) if pts is not None else None,
                pts.dim() if pts is not None else 0,
                _dtype_code(pts) if pts is not None else 0,
                _handle(bc) if bc is not None else ctypes.c_void_p(0),
                _i64_array(bc.shape) if bc is not None else None,
                _i64_array(bc.stride()) if bc is not None else None,
                bc.dim() if bc is not None else 0,
                _dtype_code(bc) if bc is not None else 0,
                0, 0, 0,
                _handle(out), _i64_array(out.shape), _i64_array(out.stride()), out.dim(),
                _dtype_code(out),
                dev,
            )
        )
        return out


class FlashCommOverlapper:
    """FlashComm-style DuoStream compute-communication overlapper for Ascend HCCL.

    Splits a linear projection + collective (``AllReduce`` or ``ReduceScatter``)
    into ``num_chunks`` micro-chunks along the leading batch/token dimension so
    chunk ``i``'s async collective runs on HCCL's dedicated comm stream while
    chunk ``i + 1``'s Cube GEMM executes concurrently on the compute stream.
    Automatically delegates to native CANN 9.2 MC2 fused ops when available.
    """

    def __init__(
        self,
        *,
        num_chunks: int = 2,
        min_tokens_for_split: int = 128,
        prefer_mc2: bool = True,
    ) -> None:
        if num_chunks < 1:
            raise ValueError("num_chunks must be >= 1")
        self.num_chunks = int(num_chunks)
        self.min_tokens_for_split = int(min_tokens_for_split)
        self.prefer_mc2 = bool(prefer_mc2)

    def matmul_all_reduce_overlap(
        self,
        x: Any,
        weight: Any,
        *,
        bias: Any = None,
        group: Any = None,
    ) -> Any:
        import tensorplay as tp
        import tensorplay.distributed as dist

        if (
            self.prefer_mc2
            and group is not None
            and getattr(x, "device", None) is not None
            and x.device.type == "npu"
            and not _MC2_MM_AR_UNSUPPORTED
        ):
            try:
                return matmul_all_reduce(x, weight, bias=bias, group=group)
            except Exception:
                pass

        world = dist.get_world_size(group) if (dist.is_available() and dist.is_initialized()) else 1
        orig_shape = tuple(x.shape)
        flat = x.reshape(-1, int(orig_shape[-1]))
        total_rows = int(flat.shape[0])

        if world <= 1:
            out = tp.matmul(flat, weight)
            if bias is not None:
                out = out + bias
            return out.reshape(*orig_shape[:-1], int(out.shape[-1]))

        chunks = self.num_chunks if total_rows >= self.min_tokens_for_split else 1
        if chunks <= 1:
            out = tp.matmul(flat, weight)
            dist.all_reduce(out, group=group)
            if bias is not None:
                out = out + bias
            return out.reshape(*orig_shape[:-1], int(out.shape[-1]))

        step = (total_rows + chunks - 1) // chunks
        out_chunks: list[Any] = []
        pending_work = None
        for r0 in range(0, total_rows, step):
            r1 = min(total_rows, r0 + step)
            y_c = tp.matmul(flat[r0:r1], weight).contiguous()
            if pending_work is not None:
                pending_work.wait()
            pending_work = dist.all_reduce(y_c, group=group, async_op=True)
            out_chunks.append(y_c)
        if pending_work is not None:
            pending_work.wait()
        out = tp.cat(out_chunks, dim=0)
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], int(out.shape[-1]))

    def matmul_reduce_scatter_overlap(
        self,
        x: Any,
        weight: Any,
        *,
        bias: Any = None,
        group: Any = None,
    ) -> Any:
        import tensorplay as tp
        import tensorplay.distributed as dist

        if (
            self.prefer_mc2
            and group is not None
            and getattr(x, "device", None) is not None
            and x.device.type == "npu"
            and not _MC2_MM_RS_UNSUPPORTED
        ):
            try:
                return matmul_reduce_scatter(x, weight, bias=bias, group=group)
            except Exception:
                pass

        world = dist.get_world_size(group) if (dist.is_available() and dist.is_initialized()) else 1
        orig_shape = tuple(x.shape)
        flat = x.reshape(-1, int(orig_shape[-1]))
        total_rows = int(flat.shape[0])
        out_dim = int(weight.shape[-1])

        if world <= 1:
            out = tp.matmul(flat, weight)
            if bias is not None:
                out = out + bias
            return out.reshape(*orig_shape[:-1], out_dim)

        if total_rows % world != 0:
            raise ValueError(
                f"matmul_reduce_scatter_overlap requires leading rows ({total_rows}) "
                f"divisible by world size ({world})"
            )
        rows_per_rank = total_rows // world
        if (
            total_rows >= self.min_tokens_for_split
            and rows_per_rank % self.num_chunks == 0
        ):
            chunks = self.num_chunks
        else:
            chunks = 1
        if chunks <= 1:
            y = tp.matmul(flat, weight).contiguous()
            out = tp.empty((rows_per_rank, out_dim), dtype=y.dtype, device=y.device)
            dist.reduce_scatter_tensor(out, y, group=group)
            if bias is not None:
                out = out + bias
            return out

        chunk_in_rows = total_rows // chunks
        chunk_out_rows = rows_per_rank // chunks
        out_chunks: list[Any] = []
        pending_work = None
        for c in range(chunks):
            r0 = c * chunk_in_rows
            r1 = r0 + chunk_in_rows
            y_c = tp.matmul(flat[r0:r1], weight).contiguous()
            o_c = tp.empty((chunk_out_rows, out_dim), dtype=y_c.dtype, device=y_c.device)
            if pending_work is not None:
                pending_work.wait()
            pending_work = dist.reduce_scatter_tensor(o_c, y_c, group=group, async_op=True)
            out_chunks.append(o_c)
        if pending_work is not None:
            pending_work.wait()
        out = tp.cat(out_chunks, dim=0)
        if bias is not None:
            out = out + bias
        return out


def register() -> None:
    """Register the ``hccl`` backend and CANN 9.2 frontier NPU ops."""
    try:
        from tensorplay.distributed import distributed_core as dc
    except Exception:
        dc = None
    if dc is not None:
        if "hccl" not in dc.Backend.backend_list:
            dc.Backend.register_backend(
                "hccl", create_process_group, devices=["npu"], _backend_type="hccl"
            )
        dc.register_device_backend("hccl", create_process_group)
    try:
        _register_frontier_ops()
    except Exception:
        pass
