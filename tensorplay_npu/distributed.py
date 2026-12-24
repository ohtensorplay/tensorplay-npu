"""HCCL process group for Ascend NPU tensors.

Registers the ``"hccl"`` distributed backend with ``tensorplay.distributed`` so
multi-card Ascend 910B/950 runs use native Huawei HCCL collectives::

    import tensorplay.distributed as dist
    import tensorplay_npu  # registers the "hccl" backend

    dist.init_process_group("hccl")
    dist.all_reduce(x)
"""

from __future__ import annotations

import ctypes
import functools
from typing import Any, List

from . import _library

__all__ = ["create_process_group", "is_available", "register"]

_DTYPE_CODES = {
    "uint8": 0,
    "int8": 1,
    "int16": 2,
    "int32": 3,
    "int64": 4,
    "float16": 5,
    "float32": 6,
    "bfloat16": 7,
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
    declare("tp_npu_hccl_all_reduce", [ptr, ptr, size, cint, cint, cint, ptr])
    declare("tp_npu_hccl_broadcast", [ptr, size, cint, cint, cint, ptr])
    declare("tp_npu_hccl_reduce", [ptr, ptr, size, cint, cint, cint, cint, ptr])
    declare("tp_npu_hccl_all_gather", [ptr, ptr, size, cint, cint, ptr])
    declare("tp_npu_hccl_reduce_scatter", [ptr, ptr, size, cint, cint, cint, ptr])
    declare("tp_npu_hccl_send", [ptr, size, cint, cint, cint, ptr])
    declare("tp_npu_hccl_recv", [ptr, size, cint, cint, cint, ptr])
    declare("tp_npu_hccl_all_to_all", [ptr, ptr, size, cint, cint, ptr])
    declare("tp_npu_hccl_synchronize", [cint])
    declare("tp_npu_hccl_last_error", [], ctypes.c_char_p)
    return lib


def _check(code: int) -> None:
    if code >= 0:
        return
    msg = _bindings().tp_npu_hccl_last_error()
    raise RuntimeError(msg.decode("utf-8", errors="replace") if msg else "HCCL call failed")


def _handle(tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _dtype_code(tensor) -> int:
    name = str(tensor.dtype).rsplit(".", 1)[-1].lower()
    if name not in _DTYPE_CODES:
        raise TypeError(f"HCCL does not support {name} tensors")
    return _DTYPE_CODES[name]


def _reduce_code(op) -> tuple[int, float | None]:
    raw = int(getattr(op, "value", op))
    if raw not in _REDUCTIONS:
        raise ValueError(f"HCCL does not support reduce op {op!r}")
    return _REDUCTIONS[raw]


class _HcclWork:
    def __init__(self, device: int, done=None) -> None:
        self._device = device
        self._done = done
        self._finished = False

    def _finish(self) -> None:
        if not self._finished:
            self._finished = True
            if self._done is not None:
                self._done()

    def is_completed(self) -> bool:
        return self._finished

    def wait(self, timeout=None) -> bool:
        _check(_bindings().tp_npu_hccl_synchronize(self._device))
        self._finish()
        return True

    def abort(self) -> None:
        raise RuntimeError("abort is unavailable for HCCL work")


class _HcclProcessGroup:
    """Collective provider for one ``hccl`` process group."""

    def __init__(self, pg: Any) -> None:
        self._pg = pg
        self._comm: ctypes.c_void_p | None = None
        self._device: int = 0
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
        store = self._pg.store
        if rank == 0:
            buf = (ctypes.c_char * info_bytes)()
            _check(lib.tp_npu_hccl_get_root_info(buf))
            store.set(key, bytes(buf))
            raw = bytes(buf)
        else:
            raw = bytes(store.get(key))
        raw_buf = ctypes.create_string_buffer(raw, info_bytes)
        comm = ctypes.c_void_p()
        _check(lib.tp_npu_hccl_comm_init(rank, world, self._device, raw_buf, ctypes.byref(comm)))
        self._comm = comm

    def destroy(self) -> None:
        if self._comm is not None:
            _bindings().tp_npu_hccl_comm_destroy(self._comm)
            self._comm = None

    def _work(self, done=None) -> _HcclWork:
        return _HcclWork(self._device, done=done)

    def allreduce(self, tensors: List[Any], op: Any):
        self.ensure()
        code, scale = _reduce_code(op)
        world = int(self._pg.size())
        for tensor in tensors:
            flat = tensor if tensor.is_contiguous() else tensor.contiguous()
            _check(
                _bindings().tp_npu_hccl_all_reduce(
                    _handle(flat), _handle(flat), int(flat.numel()),
                    _dtype_code(flat), code, self._device, self._comm,
                )
            )
            if scale is None and world > 1:
                flat.div_(float(world))
            if flat.data_ptr() != tensor.data_ptr():
                tensor.copy_(flat)
        return self._work()

    def broadcast(self, tensors: List[Any], root: int):
        self.ensure()
        for tensor in tensors:
            flat = tensor if tensor.is_contiguous() else tensor.contiguous()
            _check(
                _bindings().tp_npu_hccl_broadcast(
                    _handle(flat), int(flat.numel()),
                    _dtype_code(flat), int(root), self._device, self._comm,
                )
            )
            if flat.data_ptr() != tensor.data_ptr():
                tensor.copy_(flat)
        return self._work()

    def reduce(self, tensors: List[Any], root: int, op: Any):
        self.ensure()
        code, scale = _reduce_code(op)
        world = int(self._pg.size())
        for tensor in tensors:
            flat = tensor if tensor.is_contiguous() else tensor.contiguous()
            _check(
                _bindings().tp_npu_hccl_reduce(
                    _handle(flat), _handle(flat), int(flat.numel()),
                    _dtype_code(flat), code, int(root), self._device, self._comm,
                )
            )
            if scale is None and world > 1 and int(self._pg.rank()) == int(root):
                flat.div_(float(world))
            if flat.data_ptr() != tensor.data_ptr():
                tensor.copy_(flat)
        return self._work()

    def allgather(self, output_lists: List[List[Any]], input_tensors: List[Any]):
        import tensorplay as tp

        self.ensure()
        world = int(self._pg.size())
        for outputs, inp in zip(output_lists, input_tensors):
            flat_in = inp.contiguous().reshape(-1)
            gathered = tp.empty((world * int(flat_in.numel()),), dtype=inp.dtype, device=inp.device)
            _check(
                _bindings().tp_npu_hccl_all_gather(
                    _handle(flat_in), _handle(gathered), int(flat_in.numel()),
                    _dtype_code(flat_in), self._device, self._comm,
                )
            )
            chunk = int(flat_in.numel())
            for r, out in enumerate(outputs):
                out.copy_(gathered[r * chunk : (r + 1) * chunk].reshape(out.shape))
        return self._work()

    def reduce_scatter(self, output_tensors: List[Any], input_lists: List[List[Any]], op: Any):
        import tensorplay as tp

        self.ensure()
        code, scale = _reduce_code(op)
        world = int(self._pg.size())
        for out, inputs in zip(output_tensors, input_lists):
            packed = tp.cat([t.contiguous().reshape(-1) for t in inputs], dim=0)
            flat_out = out.contiguous().reshape(-1)
            _check(
                _bindings().tp_npu_hccl_reduce_scatter(
                    _handle(packed), _handle(flat_out), int(flat_out.numel()),
                    _dtype_code(flat_out), code, self._device, self._comm,
                )
            )
            if scale is None and world > 1:
                flat_out.div_(float(world))
            if flat_out.data_ptr() != out.data_ptr():
                out.copy_(flat_out.reshape(out.shape))
        return self._work()

    def alltoall_base(self, output: Any, inp: Any, output_split_sizes=None, input_split_sizes=None):
        self.ensure()
        world = int(self._pg.size())
        flat_in = inp.contiguous().reshape(-1)
        flat_out = output.contiguous().reshape(-1)
        per_rank = int(flat_in.numel()) // world
        _check(
            _bindings().tp_npu_hccl_all_to_all(
                _handle(flat_in), _handle(flat_out), per_rank,
                _dtype_code(flat_in), self._device, self._comm,
            )
        )
        if flat_out.data_ptr() != output.data_ptr():
            output.copy_(flat_out.reshape(output.shape))
        return self._work()

    def send(self, tensors: List[Any], dst: int, tag: int):
        self.ensure()
        tensor = tensors[0].contiguous()
        _check(
            _bindings().tp_npu_hccl_send(
                _handle(tensor), int(tensor.numel()), _dtype_code(tensor),
                int(dst), self._device, self._comm,
            )
        )
        return self._work()

    def recv(self, tensors: List[Any], src: int, tag: int):
        self.ensure()
        tensor = tensors[0]
        flat = tensor if tensor.is_contiguous() else tensor.contiguous()
        _check(
            _bindings().tp_npu_hccl_recv(
                _handle(flat), int(flat.numel()), _dtype_code(flat),
                int(src), self._device, self._comm,
            )
        )
        if flat.data_ptr() != tensor.data_ptr():
            tensor.copy_(flat)
        return self._work()

    def barrier(self, timeout_ms: int = 0):
        import tensorplay as tp

        self.ensure()
        if self._barrier_buf is None:
            self._barrier_buf = tp.zeros((1,), dtype=tp.float32, device=f"npu:{self._device}")
        _check(
            _bindings().tp_npu_hccl_all_reduce(
                _handle(self._barrier_buf), _handle(self._barrier_buf), 1,
                _DTYPE_CODES["float32"], _SUM_CODE, self._device, self._comm,
            )
        )
        return self._work()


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


def register() -> None:
    """Register the ``hccl`` backend with ``tensorplay.distributed``."""
    try:
        from tensorplay.distributed import distributed_core as dc
    except Exception:
        return
    if "hccl" not in dc.Backend.backend_list:
        dc.Backend.register_backend(
            "hccl", create_process_group, devices=["npu"], _backend_type="hccl"
        )
    dc.register_device_backend("hccl", create_process_group)
