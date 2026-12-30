"""Huawei Ascend NPU device backend for TensorPlay (CANN 9.2+ / Ascend A3).

The backend fills TensorPlay's out-of-tree PrivateUse1 device slot via
StableABI v1.0: memory comes from a next-gen caching + VMM allocator with
graph-private MemPools, kernels run as CANN 9.2+ ``aclnn`` calls over a
lock-free launch pipeline, native ACLGraph (``aclmdlRI``) powers
``tp.npu.NPUGraph`` / ``tp.accelerator.Graph``, and cross-chip transfers use
direct HCCS peer-to-peer DMA.

    import tensorplay as tp
    import tensorplay_npu  # or let the tensorplay.backends entry point load it

    x = tp.randn(64, 64, device="npu")
    y = (x @ x).relu().sum()

The native extension auto-detects the installed CANN toolkit
(``$ASCEND_TOOLKIT_HOME`` / ``$ASCEND_HOME_PATH`` /
``/usr/local/Ascend/ascend-toolkit/latest`` / ``/usr/local/Ascend/cann``) and
caches compiled objects under ``$TENSORPLAY_EXTENSIONS_DIR`` (default
``~/.cache/tensorplay_extensions``).
"""

from __future__ import annotations

import ctypes
import os
import threading

# Enable 4 KiB-aligned Transparent Huge Pages (2 MiB THP) in TensorPlay's CPU
# allocator before the first >=2 MiB host tensor is allocated, unlocking full
# Ascend A3 HCCS/PCIe DMA bandwidth (~50 GB/s H2D, ~36+ GB/s D2H).
os.environ.setdefault("THP_MEM_ALLOC_ENABLE", "1")

from . import _build as _builder
from . import utils
from .utils import AscendExtension, BuildExtension, resolve_symbol

__all__ = [
    "AscendExtension",
    "BuildExtension",
    "ascend_home",
    "compiler",
    "distributed",
    "is_loaded",
    "library",
    "load",
    "load_custom_ops",
    "mega_ops",
    "set_host_call_counting",
    "reset_host_call_counts",
    "host_call_counts",
    "resolve_symbol",
    "utils",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCK = threading.RLock()
_LIB: ctypes.CDLL | None = None


def ascend_home() -> str:
    """Root of the CANN toolkit the backend builds against."""
    return _builder.ascend_home()


def is_loaded() -> bool:
    return _LIB is not None


def _library() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError("the NPU backend is not loaded; call tensorplay_npu.load()")
    return _LIB


def _build(verbose: bool) -> ctypes.CDLL:
    return _builder.build(verbose=verbose)


def _tensor_record_stream(self, stream) -> None:
    """Marks the tensor's storage as in use on ``stream``."""
    from . import runtime

    runtime.record_stream(self, stream)


def _configure_c_api(lib: ctypes.CDLL) -> None:
    lib.tp_npu_last_error.restype = ctypes.c_char_p
    lib.tp_npu_init.restype = ctypes.c_int
    lib.tp_npu_device_count.restype = ctypes.c_int
    lib.tp_npu_memory_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    lib.tp_npu_memory_stat_count.restype = ctypes.c_int
    lib.tp_npu_reset_peak_memory_stats.argtypes = [ctypes.c_int]
    lib.tp_npu_reset_accumulated_memory_stats.argtypes = [ctypes.c_int]
    lib.tp_npu_expandable_segments_enabled.restype = ctypes.c_int
    lib.tp_npu_empty_cache.restype = None
    lib.tp_npu_empty_pinned_cache.restype = None
    lib.tp_npu_record_stream.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tp_npu_record_stream_on.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.tp_npu_is_pinned_ptr.argtypes = [ctypes.c_void_p]
    lib.tp_npu_is_pinned_ptr.restype = ctypes.c_int

    # Direct raw allocator & launch-flush ABI (runtime + Triton-Ascend 3.6).
    lib.tp_npu_raw_alloc.argtypes = [ctypes.c_uint64, ctypes.c_int]
    lib.tp_npu_raw_alloc.restype = ctypes.c_void_p
    lib.tp_npu_raw_delete.argtypes = [ctypes.c_void_p]
    lib.tp_npu_raw_delete.restype = None
    lib.tp_npu_flush_launches.argtypes = [ctypes.c_int]
    lib.tp_npu_flush_launches.restype = None

    # Streams.
    lib.tp_npu_current_stream.argtypes = [ctypes.c_int]
    lib.tp_npu_current_stream.restype = ctypes.c_uint64
    lib.tp_npu_default_stream.argtypes = [ctypes.c_int]
    lib.tp_npu_default_stream.restype = ctypes.c_uint64
    lib.tp_npu_stream_create.argtypes = [ctypes.c_int]
    lib.tp_npu_stream_create.restype = ctypes.c_uint64
    lib.tp_npu_stream_destroy.argtypes = [ctypes.c_uint64, ctypes.c_int]
    lib.tp_npu_set_current_stream.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.tp_npu_stream_synchronize.argtypes = [ctypes.c_uint64, ctypes.c_int]
    lib.tp_npu_stream_query.argtypes = [ctypes.c_uint64, ctypes.c_int]
    lib.tp_npu_stream_query.restype = ctypes.c_int
    lib.tp_npu_stream_wait_event.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.tp_npu_device_name.restype = ctypes.c_char_p

    # Peer-to-peer.
    lib.tp_npu_can_device_access_peer.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.tp_npu_can_device_access_peer.restype = ctypes.c_int
    lib.tp_npu_enable_peer_access.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.tp_npu_enable_peer_access.restype = ctypes.c_int

    # Events.
    lib.tp_npu_event_create.argtypes = [ctypes.c_int]
    lib.tp_npu_event_create.restype = ctypes.c_uint64
    lib.tp_npu_event_record.argtypes = [ctypes.c_uint64, ctypes.c_int]
    lib.tp_npu_event_record_on_stream.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.tp_npu_event_synchronize.argtypes = [ctypes.c_uint64]
    lib.tp_npu_event_query.argtypes = [ctypes.c_uint64]
    lib.tp_npu_event_query.restype = ctypes.c_int
    lib.tp_npu_event_elapsed_ms.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.tp_npu_event_elapsed_ms.restype = ctypes.c_double
    lib.tp_npu_event_destroy.argtypes = [ctypes.c_uint64]

    # Private memory pools.
    lib.tp_npu_next_mem_pool_id.argtypes = []
    lib.tp_npu_next_mem_pool_id.restype = ctypes.c_uint64
    lib.tp_npu_begin_allocate_to_pool.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.tp_npu_begin_allocate_to_pool.restype = ctypes.c_int
    lib.tp_npu_end_allocate_to_pool.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.tp_npu_end_allocate_to_pool.restype = ctypes.c_int
    lib.tp_npu_release_mem_pool.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.tp_npu_release_mem_pool.restype = ctypes.c_int
    lib.tp_npu_mem_pool_use_count.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.tp_npu_mem_pool_use_count.restype = ctypes.c_int64

    # Native ACLGraph (aclmdlRI).
    lib.tp_npu_graph_create.argtypes = []
    lib.tp_npu_graph_create.restype = ctypes.c_uint64
    lib.tp_npu_graph_destroy.argtypes = [ctypes.c_uint64]
    lib.tp_npu_graph_destroy.restype = None
    lib.tp_npu_graph_capture_begin.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    lib.tp_npu_graph_capture_begin.restype = ctypes.c_int
    lib.tp_npu_graph_capture_end.argtypes = [ctypes.c_uint64]
    lib.tp_npu_graph_capture_end.restype = ctypes.c_int
    lib.tp_npu_graph_instantiate.argtypes = [ctypes.c_uint64]
    lib.tp_npu_graph_instantiate.restype = ctypes.c_int
    lib.tp_npu_graph_replay.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.tp_npu_graph_replay.restype = ctypes.c_int
    lib.tp_npu_graph_update.argtypes = [ctypes.c_uint64]
    lib.tp_npu_graph_update.restype = ctypes.c_int
    lib.tp_npu_graph_reset.argtypes = [ctypes.c_uint64]
    lib.tp_npu_graph_reset.restype = ctypes.c_int
    lib.tp_npu_graph_pool_id.argtypes = [ctypes.c_uint64]
    lib.tp_npu_graph_pool_id.restype = ctypes.c_uint64
    lib.tp_npu_graph_device.argtypes = [ctypes.c_uint64]
    lib.tp_npu_graph_device.restype = ctypes.c_int
    lib.tp_npu_graph_enable_debug_mode.argtypes = [ctypes.c_uint64]
    lib.tp_npu_graph_enable_debug_mode.restype = ctypes.c_int
    lib.tp_npu_graph_debug_dump.argtypes = [
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.tp_npu_graph_debug_dump.restype = ctypes.c_int
    lib.tp_npu_is_current_stream_capturing.argtypes = [ctypes.c_int]
    lib.tp_npu_is_current_stream_capturing.restype = ctypes.c_int

    # Host-fallback call counting.
    lib.tp_npu_set_host_call_counting.argtypes = [ctypes.c_int]
    lib.tp_npu_reset_host_call_counts.argtypes = []
    lib.tp_npu_host_call_count_count.restype = ctypes.c_int
    lib.tp_npu_host_call_counts.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
    ]
    lib.tp_npu_host_call_counts.restype = ctypes.c_int

    # Native CANN aclnnLSTM + aclnnLstmBackward single-layer fast path.
    lib.tp_npu_aclnn_lstm_available.argtypes = []
    lib.tp_npu_aclnn_lstm_available.restype = ctypes.c_int
    lib.tp_npu_aclnn_lstm_layer_fwd.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.tp_npu_aclnn_lstm_layer_fwd.restype = ctypes.c_int
    lib.tp_npu_aclnn_lstm_layer_bwd.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.tp_npu_aclnn_lstm_layer_bwd.restype = ctypes.c_int


def load(verbose: bool = False) -> None:
    """Build (once) and load the native backend, then name the device."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return
        import tensorplay as tp

        lib = _build(verbose)
        _configure_c_api(lib)
        if lib.tp_npu_init() != 0:
            err = lib.tp_npu_last_error()
            detail = err.decode("utf-8", "replace") if err else "unknown error"
            raise RuntimeError(f"initializing the NPU backend failed: {detail}")
        _LIB = lib

        tp.utils.rename_privateuse1_backend("npu")
        tp.utils.generate_methods_for_privateuse1_backend()
        from . import runtime

        tp._register_device_module("npu", runtime)
        if not hasattr(tp.Tensor, "record_stream"):
            tp.Tensor.record_stream = _tensor_record_stream

        from . import distributed as _distributed

        _distributed.register()

        custom = os.environ.get("TENSORPLAY_NPU_CUSTOM_OPS")
        if custom:
            load_custom_ops(
                *(path for path in custom.split(":") if path), verbose=verbose
            )

        from . import _stax_npu

        _stax_npu.register_stax_npu_backend()
        _patch_optim_for_npu()
        _patch_checkpoint_for_npu()
        _register_native_lstm_for_npu()

        from . import mega_ops as _mega_ops

        _mega_ops.register_mega_backend()


def _register_native_lstm_for_npu() -> None:
    """Register CANN aclnnLSTM + aclnnLstmBackward per-layer-direction fast path."""
    if _LIB is None or _LIB.tp_npu_aclnn_lstm_available() == 0:
        return
    try:
        import tensorplay as tp
        import tensorplay.nn.functional as F
        from tensorplay.nn.modules import rnn as _rnn_mod
    except Exception:
        return
    if not hasattr(_rnn_mod, "register_native_lstm_backend"):
        return

    _DTYPE_CODES = {
        tp.float32: 0,
        tp.float16: 1,
        tp.bfloat16: 2,
    }

    class _AclnnLstmSingleLayer(tp.autograd.Function):
        @staticmethod
        def forward(ctx, x, h0, c0, w_ih, w_hh, b_ih, b_hh, has_biases: bool, train: bool):
            x_c = x.contiguous()
            h0_c = h0.contiguous()
            c0_c = c0.contiguous()
            wih_c = w_ih.contiguous()
            whh_c = w_hh.contiguous()
            bih_c = b_ih.contiguous() if (has_biases and b_ih is not None) else None
            bhh_c = b_hh.contiguous() if (has_biases and b_hh is not None) else None

            T, B, D = x_c.shape
            H = h0_c.shape[2]
            dev = 0 if x_c.device.index is None else int(x_c.device.index)
            dt_code = _DTYPE_CODES[x_c.dtype]
            y = tp.empty((T, B, H), dtype=x_c.dtype, device=x_c.device)
            hy = tp.empty((1, B, H), dtype=x_c.dtype, device=x_c.device)
            cy = tp.empty((1, B, H), dtype=x_c.dtype, device=x_c.device)
            i_o = tp.empty((T, B, H), dtype=x_c.dtype, device=x_c.device)
            j_o = tp.empty((T, B, H), dtype=x_c.dtype, device=x_c.device)
            f_o = tp.empty((T, B, H), dtype=x_c.dtype, device=x_c.device)
            o_o = tp.empty((T, B, H), dtype=x_c.dtype, device=x_c.device)
            h_o = tp.empty((T, B, H), dtype=x_c.dtype, device=x_c.device)
            c_o = tp.empty((T, B, H), dtype=x_c.dtype, device=x_c.device)
            tc_o = tp.empty((T, B, H), dtype=x_c.dtype, device=x_c.device)

            st = _LIB.tp_npu_aclnn_lstm_layer_fwd(
                dev, dt_code, T, B, D, H,
                1 if has_biases else 0, 1 if train else 0,
                x_c.data_ptr(), h0_c.data_ptr(), c0_c.data_ptr(),
                wih_c.data_ptr(), whh_c.data_ptr(),
                bih_c.data_ptr() if bih_c is not None else 0,
                bhh_c.data_ptr() if bhh_c is not None else 0,
                y.data_ptr(), hy.data_ptr(), cy.data_ptr(),
                i_o.data_ptr(), j_o.data_ptr(), f_o.data_ptr(), o_o.data_ptr(),
                h_o.data_ptr(), c_o.data_ptr(), tc_o.data_ptr(),
            )
            if st != 0:
                raise RuntimeError(f"aclnnLSTM failed with status {st}")
            ctx.has_biases = bool(has_biases)
            ctx.dev = dev
            ctx.dt_code = dt_code
            ctx.dims = (T, B, D, H)
            if has_biases:
                ctx.save_for_backward(
                    x_c, h0_c, c0_c, wih_c, whh_c, bih_c, bhh_c,
                    i_o, j_o, f_o, o_o, h_o, c_o, tc_o,
                )
            else:
                ctx.save_for_backward(
                    x_c, h0_c, c0_c, wih_c, whh_c,
                    i_o, j_o, f_o, o_o, h_o, c_o, tc_o,
                )
            return y, hy, cy

        @staticmethod
        def backward(ctx, grad_y, grad_hy, grad_cy):
            saved = ctx.saved_tensors
            has_biases = ctx.has_biases
            if has_biases:
                (
                    x_c,
                    h0_c,
                    c0_c,
                    wih_c,
                    whh_c,
                    bih_c,
                    bhh_c,
                    i_o,
                    j_o,
                    f_o,
                    o_o,
                    h_o,
                    c_o,
                    tc_o,
                ) = saved
            else:
                x_c, h0_c, c0_c, wih_c, whh_c, i_o, j_o, f_o, o_o, h_o, c_o, tc_o = saved
                bih_c = bhh_c = None

            T, B, D, H = ctx.dims
            dy_c = (
                grad_y.contiguous()
                if grad_y is not None
                else tp.zeros((T, B, H), dtype=x_c.dtype, device=x_c.device)
            )
            dh_c = grad_hy.contiguous() if grad_hy is not None else None
            dc_c = grad_cy.contiguous() if grad_cy is not None else None

            dx = tp.empty((T, B, D), dtype=x_c.dtype, device=x_c.device)
            dh0 = tp.empty((1, B, H), dtype=x_c.dtype, device=x_c.device)
            dc0 = tp.empty((1, B, H), dtype=x_c.dtype, device=x_c.device)
            dwih = tp.empty((4 * H, D), dtype=x_c.dtype, device=x_c.device)
            dwhh = tp.empty((4 * H, H), dtype=x_c.dtype, device=x_c.device)
            dbih = tp.empty((4 * H,), dtype=x_c.dtype, device=x_c.device) if has_biases else None
            dbhh = tp.empty((4 * H,), dtype=x_c.dtype, device=x_c.device) if has_biases else None

            st = _LIB.tp_npu_aclnn_lstm_layer_bwd(
                ctx.dev, ctx.dt_code, T, B, D, H, 1 if has_biases else 0,
                x_c.data_ptr(), h0_c.data_ptr(), c0_c.data_ptr(),
                wih_c.data_ptr(), whh_c.data_ptr(),
                bih_c.data_ptr() if bih_c is not None else 0,
                bhh_c.data_ptr() if bhh_c is not None else 0,
                dy_c.data_ptr(),
                dh_c.data_ptr() if dh_c is not None else 0,
                dc_c.data_ptr() if dc_c is not None else 0,
                i_o.data_ptr(), j_o.data_ptr(), f_o.data_ptr(), o_o.data_ptr(),
                h_o.data_ptr(), c_o.data_ptr(), tc_o.data_ptr(),
                dx.data_ptr(), dh0.data_ptr(), dc0.data_ptr(),
                dwih.data_ptr(), dwhh.data_ptr(),
                dbih.data_ptr() if dbih is not None else 0,
                dbhh.data_ptr() if dbhh is not None else 0,
            )
            if st != 0:
                raise RuntimeError(f"aclnnLstmBackward failed with status {st}")
            return dx, dh0, dc0, dwih, dwhh, dbih, dbhh, None, None

    def _run_native_npu_lstm(
        input,
        hx,
        flat_weights,
        has_biases,
        num_layers,
        dropout_p,
        train,
        bidirectional,
        batch_first,
    ):
        if input.dim() != 3 or input.dtype not in _DTYPE_CODES or not flat_weights:
            return None
        seq_len = input.size(1) if batch_first else input.size(0)
        batch_size = input.size(0) if batch_first else input.size(1)
        if seq_len <= 0 or batch_size <= 0 or num_layers <= 0:
            return None
        if any(t.device.type != "npu" for t in (hx[0], hx[1], *flat_weights)):
            return None

        try:
            autocast_on = bool(tp.is_autocast_enabled("npu"))
            ac_dtype = tp.get_autocast_dtype("npu") if autocast_on else None
        except Exception:
            autocast_on = False
            ac_dtype = None

        w0_dtype = flat_weights[0].dtype
        if not autocast_on:
            if hx[0].dtype != input.dtype or hx[1].dtype != input.dtype:
                return None
            if any(w.dtype != input.dtype for w in flat_weights):
                return None

        # CANN aclnnLSTM supports DT_FLOAT and DT_FLOAT16 (not DT_BFLOAT16).
        # Under BF16 autocast with FP32 weights, run directly in FP32 without
        # redundant fp32->bf16->fp32 weight casts (matching torch_npu's FP32
        # LSTM autocast policy). Explicit BF16 weights cast back to BF16.
        if autocast_on and ac_dtype == tp.float16:
            compute_dtype = tp.float16
            out_dtype = tp.float16
        elif autocast_on and ac_dtype == tp.bfloat16:
            compute_dtype = tp.float32
            out_dtype = tp.bfloat16 if w0_dtype == tp.bfloat16 else tp.float32
        elif input.dtype == tp.bfloat16:
            compute_dtype = tp.float32
            out_dtype = tp.bfloat16
        else:
            compute_dtype = input.dtype
            out_dtype = input.dtype

        if input.dtype != compute_dtype:
            input = input.to(compute_dtype)
        h0 = hx[0] if hx[0].dtype == compute_dtype else hx[0].to(compute_dtype)
        c0 = hx[1] if hx[1].dtype == compute_dtype else hx[1].to(compute_dtype)
        if any(w.dtype != compute_dtype for w in flat_weights):
            flat_weights = [
                w if w.dtype == compute_dtype else w.to(compute_dtype)
                for w in flat_weights
            ]
        x = input.transpose(0, 1).contiguous() if batch_first else input
        dirs = 2 if bidirectional else 1
        step = 4 if has_biases else 2
        hns = []
        cns = []
        grad_on = tp.is_grad_enabled()
        layer_in = x
        idx = 0
        for layer in range(num_layers):
            dir_outs = []
            for d in range(dirs):
                w_ih = flat_weights[idx]
                w_hh = flat_weights[idx + 1]
                b_ih = flat_weights[idx + 2] if has_biases else None
                b_hh = flat_weights[idx + 3] if has_biases else None
                idx += step
                lh0 = h0.narrow(0, layer * dirs + d, 1)
                lc0 = c0.narrow(0, layer * dirs + d, 1)
                inp_d = tp.flip(layer_in, [0]) if d == 1 else layer_in
                if grad_on:
                    y_d, hy_d, cy_d = _AclnnLstmSingleLayer.apply(
                        inp_d, lh0, lc0, w_ih, w_hh, b_ih, b_hh, has_biases, train
                    )
                else:
                    y_d, hy_d, cy_d = _AclnnLstmSingleLayer.forward(
                        type("_Dummy", (), {"save_for_backward": lambda *a: None})(),
                        inp_d, lh0, lc0, w_ih, w_hh, b_ih, b_hh, has_biases, False,
                    )
                if d == 1:
                    y_d = tp.flip(y_d, [0])
                dir_outs.append(y_d)
                hns.append(hy_d)
                cns.append(cy_d)
            layer_out = dir_outs[0] if dirs == 1 else tp.cat(dir_outs, 2)
            if dropout_p != 0.0 and train and layer < num_layers - 1:
                layer_in = F.dropout(layer_out, dropout_p, True)
            else:
                layer_in = layer_out
        out = layer_in.transpose(0, 1) if batch_first else layer_in
        hn = tp.cat(hns, 0)
        cn = tp.cat(cns, 0)
        if out_dtype != compute_dtype:
            out = out.to(out_dtype)
            hn = hn.to(out_dtype)
            cn = cn.to(out_dtype)
        return out, hn, cn

    _rnn_mod.register_native_lstm_backend("npu", _run_native_npu_lstm)


def _patch_optim_for_npu() -> None:
    """Register ``npu`` as a foreach/fused/capturable optimizer device and route
    default NPU ``Adam``/``AdamW`` to single-kernel ``aclnnFusedAdamw``.
    """
    import functools

    import tensorplay as tp
    from tensorplay.optim import adam as _adam_mod
    from tensorplay.optim import adamw as _adamw_mod
    from tensorplay.optim import optimizer as _opt_mod
    from tensorplay.utils import _foreach_utils

    if getattr(_foreach_utils, "_npu_patched", False):
        return
    _foreach_utils._npu_patched = True

    orig_foreach = _foreach_utils._get_foreach_kernels_supported_devices
    orig_fused = _foreach_utils._get_fused_kernels_supported_devices
    orig_capturable = _opt_mod._get_capturable_supported_devices

    def _foreach_devices() -> list[str]:
        devs = list(orig_foreach())
        if "npu" not in devs:
            devs.append("npu")
        return devs

    def _fused_devices() -> list[str]:
        devs = list(orig_fused())
        if "npu" not in devs:
            devs.append("npu")
        return devs

    def _capturable_devices(supports_xla: bool = True) -> list[str]:
        devs = list(orig_capturable(supports_xla))
        if "npu" not in devs:
            devs.append("npu")
        return devs

    _foreach_utils._get_foreach_kernels_supported_devices = _foreach_devices
    _foreach_utils._get_fused_kernels_supported_devices = _fused_devices
    _opt_mod._get_foreach_kernels_supported_devices = _foreach_devices
    _opt_mod._get_fused_kernels_supported_devices = _fused_devices
    _opt_mod._get_capturable_supported_devices = _capturable_devices
    _adam_mod._get_capturable_supported_devices = _capturable_devices

    try:
        from tensorplay.optim import swa_utils as _swa_mod

        _swa_mod._get_foreach_kernels_supported_devices = _foreach_devices
    except Exception:
        pass

    orig_moments_dtype = _adam_mod._moments_dtype

    def _npu_moments_dtype(param, group):
        if param.device.type == "npu":
            return param.dtype
        return orig_moments_dtype(param, group)

    _adam_mod._moments_dtype = _npu_moments_dtype

    _native_dtypes = (tp.float32, tp.bfloat16, tp.float16)
    orig_adam = _adam_mod.adam

    @functools.wraps(orig_adam)
    def _npu_adam(
        params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps,
        foreach=None, capturable=False, differentiable=False, fused=None,
        grad_scale=None, found_inf=None, has_complex=False,
        decoupled_weight_decay=False, *, amsgrad, beta1, beta2, lr,
        weight_decay, eps, maximize,
    ):
        if (
            fused is None
            and foreach is None
            and not capturable
            and not differentiable
            and not has_complex
            and not tp.compiler.is_compiling()
            and params
            and not isinstance(beta1, tp.Tensor)
            and not isinstance(beta2, tp.Tensor)
            and not isinstance(weight_decay, tp.Tensor)
            and not isinstance(eps, tp.Tensor)
            and all(
                p.device.type == "npu"
                and p.dtype in _native_dtypes
                and g.device.type == "npu"
                and g.dtype == p.dtype
                and m.device.type == "npu"
                and m.dtype == p.dtype
                and v.device.type == "npu"
                and v.dtype == p.dtype
                for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs)
            )
            and (
                not amsgrad
                or all(
                    mv.device.type == "npu" and mv.dtype == p.dtype
                    for p, mv in zip(params, max_exp_avg_sqs)
                )
            )
        ):
            fused = True
            foreach = False
        return orig_adam(
            params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps,
            foreach=foreach, capturable=capturable,
            differentiable=differentiable, fused=fused,
            grad_scale=grad_scale, found_inf=found_inf,
            has_complex=has_complex,
            decoupled_weight_decay=decoupled_weight_decay,
            amsgrad=amsgrad, beta1=beta1, beta2=beta2, lr=lr,
            weight_decay=weight_decay, eps=eps, maximize=maximize,
        )

    _adam_mod.adam = _npu_adam
    _adamw_mod.adam = _npu_adam


def _patch_checkpoint_for_npu() -> None:
    """Include ``npu`` in activation-checkpoint autocast state capture.

    Core ``tensorplay.utils.checkpoint._capture_autocast_states`` queries
    ``"privateuse1"``, which raises after ``rename_privateuse1_backend("npu")``.
    """
    import functools

    import tensorplay as tp
    from tensorplay.utils import checkpoint as _ckpt_mod

    if getattr(_ckpt_mod, "_npu_autocast_patched", False):
        return
    _ckpt_mod._npu_autocast_patched = True

    orig_capture = _ckpt_mod._capture_autocast_states

    @functools.wraps(orig_capture)
    def _npu_capture_autocast_states():
        states = list(orig_capture())
        if not any(entry[0] == "npu" for entry in states):
            try:
                avail_fn = getattr(tp.amp, "is_autocast_available", None)
                if not callable(avail_fn) or avail_fn("npu"):
                    cache_enabled = True
                    try:
                        cache_enabled = bool(tp.is_autocast_cache_enabled())
                    except Exception:
                        cache_enabled = True
                    states.append(
                        (
                            "npu",
                            bool(tp.is_autocast_enabled("npu")),
                            tp.get_autocast_dtype("npu"),
                            cache_enabled,
                        )
                    )
            except Exception:
                pass
        return states

    _ckpt_mod._capture_autocast_states = _npu_capture_autocast_states


def set_host_call_counting(enabled: bool = True) -> None:
    """Turns per-operator counting of host-fallback calls on or off."""
    _library().tp_npu_set_host_call_counting(1 if enabled else 0)


def reset_host_call_counts() -> None:
    """Clears the per-operator host-fallback counts."""
    _library().tp_npu_reset_host_call_counts()


def host_call_counts() -> list[tuple[str, int]]:
    """Operators that ran on the host through the fallback, most used first."""
    lib = _library()
    total = int(lib.tp_npu_host_call_count_count())
    if total <= 0:
        return []
    stride = 96
    names = ctypes.create_string_buffer(stride * total)
    counts = (ctypes.c_int64 * total)()
    written = int(
        lib.tp_npu_host_call_counts(
            ctypes.cast(names, ctypes.c_char_p), stride, counts, total
        )
    )
    entries = []
    for i in range(written):
        raw = names.raw[i * stride : (i + 1) * stride].split(b"\0", 1)[0]
        entries.append((raw.decode("utf-8", "replace"), int(counts[i])))
    entries.sort(key=lambda entry: -entry[1])
    return entries


def _autoload() -> None:
    """``tensorplay.backends`` entry point: load when the toolkit is present."""
    if _builder.available():
        load()


def _resolve_custom_path(spec: str) -> str:
    """Absolute path for a custom-op library, searching vendor install dirs."""
    if os.path.sep in spec or spec.startswith("."):
        path = os.path.abspath(spec)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"custom operator library not found: {spec}")
        return path
    search = [
        *_builder.custom_op_dirs(),
        os.path.join(ascend_home(), "lib64"),
        os.path.join(ascend_home(), "lib"),
    ]
    for directory in search:
        candidate = os.path.join(directory, spec)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"custom operator library {spec!r} not found; searched "
        + ", ".join(search)
    )


def load_custom_ops(*paths: str, verbose: bool = False) -> list[str]:
    """Register Ascend C custom operator libraries for ``aclnn`` dispatch."""
    if not paths:
        raise ValueError("load_custom_ops() needs at least one library path")
    lib = _library()
    entry = getattr(lib, "tp_npu_load_custom_ops", None)
    if entry is None:
        raise RuntimeError("the loaded NPU backend does not support custom operators")
    resolved = [_resolve_custom_path(path) for path in paths]
    if verbose:
        for path in resolved:
            print(f"loading custom operators from {path}")
    entry.argtypes = [ctypes.c_char_p]
    entry.restype = ctypes.c_int
    if entry(":".join(resolved).encode("utf-8")) != 0:
        raise RuntimeError(
            f"loading the custom operator libraries failed: {', '.join(resolved)}"
        )
    return resolved


def __getattr__(name: str):
    if name in ("library", "distributed", "compiler", "mega_ops"):
        import importlib

        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
