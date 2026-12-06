"""``tensorplay.npu``: device management and memory statistics."""

from __future__ import annotations

import contextlib
import ctypes

import tensorplay as tp

from . import _library

__all__ = [
    "current_device", "current_stream", "device", "device_count", "empty_cache",
    "get_device_name", "is_available", "is_initialized", "max_memory_allocated",
    "max_memory_reserved", "mem_get_info", "memory_allocated", "memory_reserved",
    "memory_stats", "reset_peak_memory_stats", "set_device", "synchronize", "Event",
]


def is_available() -> bool:
    return tp._C._privateuse1_is_available()


def is_initialized() -> bool:
    return True


def device_count() -> int:
    return tp._C._privateuse1_device_count()


def current_device() -> int:
    return tp._C._privateuse1_current_device()


def _index(device=None) -> int:
    if device is None:
        return current_device()
    if isinstance(device, int):
        return device
    index = tp.device(device).index
    return current_device() if index is None or index < 0 else index


def set_device(device) -> None:
    tp._C._privateuse1_set_device(_index(device))


@contextlib.contextmanager
def device(index):
    """Make ``index`` the current NPU device inside the block."""
    previous = current_device()
    set_device(index)
    try:
        yield
    finally:
        set_device(previous)


def synchronize(device=None) -> None:
    tp._C._privateuse1_synchronize(_index(device))


def current_stream(device=None) -> int:
    """Raw handle of the stream this backend issues its work on.

    It is the same stream the operator kernels, copies and allocator reuse
    are ordered on, so a compiled kernel launched with it stays in program
    order with the rest of the tensor's work.
    """

    return int(_library().tp_npu_current_stream(_index(device)))


def get_device_name(device=None) -> str:
    """SoC name the driver reports for the device, e.g. ``Ascend910B4``."""
    _index(device)
    name = _library().tp_npu_device_name()
    return name.decode() if isinstance(name, bytes) else str(name)


class Event:
    """A timestamp recorded on a stream, used to time a kernel.

    The interval between two events is what a compiled kernel is measured by:
    the first is recorded before the launch and the second after it, so the
    number is the time the work took on the device rather than the time the
    call took to return.
    """

    __slots__ = ("_handle",)

    def __init__(self, enable_timing: bool = False) -> None:
        del enable_timing  # every event this runtime creates carries a timestamp
        self._handle = int(_library().tp_npu_event_create())

    def record(self, device=None) -> None:
        _library().tp_npu_event_record(self._handle, _index(device))

    def synchronize(self) -> None:
        _library().tp_npu_event_synchronize(self._handle)

    def elapsed_time(self, end: "Event") -> float:
        return float(
            _library().tp_npu_event_elapsed_ms(self._handle, end._handle)
        )

    def __del__(self) -> None:
        handle = getattr(self, "_handle", 0)
        if handle:
            _library().tp_npu_event_destroy(handle)
            self._handle = 0


def memory_stats(device=None) -> dict[str, int]:
    out = (ctypes.c_int64 * 4)()
    _library().tp_npu_memory_stats(_index(device), out)
    return {
        "allocated_bytes": out[0],
        "reserved_bytes": out[1],
        "peak_allocated_bytes": out[2],
        "peak_reserved_bytes": out[3],
    }


def memory_allocated(device=None) -> int:
    return memory_stats(device)["allocated_bytes"]


def memory_reserved(device=None) -> int:
    return memory_stats(device)["reserved_bytes"]


def max_memory_allocated(device=None) -> int:
    return memory_stats(device)["peak_allocated_bytes"]


def max_memory_reserved(device=None) -> int:
    return memory_stats(device)["peak_reserved_bytes"]


def reset_peak_memory_stats(device=None) -> None:
    _library().tp_npu_reset_peak_memory_stats(_index(device))


def empty_cache() -> None:
    """Return cached, unused device memory to the driver."""
    _library().tp_npu_empty_cache()


def mem_get_info(device=None) -> tuple[int, int]:
    """(free, total) bytes on the device, as the driver reports them."""
    return tuple(tp._C._accelerator_getMemoryInfo(_index(device)))
