"""``tensorplay.npu``: device management, streams and memory statistics."""

from __future__ import annotations

import collections
import contextlib
import ctypes

import tensorplay as tp

from . import _library

__all__ = [
    "Event",
    "Stream",
    "caching_allocator_alloc",
    "caching_allocator_delete",
    "current_device",
    "current_stream",
    "default_stream",
    "device",
    "device_count",
    "empty_cache",
    "empty_pinned_cache",
    "get_allocator_backend",
    "get_device_name",
    "is_available",
    "is_initialized",
    "max_memory_allocated",
    "max_memory_reserved",
    "mem_get_info",
    "memory_allocated",
    "memory_reserved",
    "memory_stats",
    "memory_stats_as_nested_dict",
    "record_stream",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "set_device",
    "set_stream",
    "stream",
    "synchronize",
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


class Stream:
    """A linear sequence of work on one device.

    Work submitted to a stream runs in the order it was submitted; two streams
    have no order between them unless an event ties them together.  Every
    thread starts on its device's default stream, so kernels, copies and
    allocator reuse stay in program order until a caller selects another one.

    Arguments:
        device: the device the stream belongs to; the current device when
            ``None`` or a negative index.
    """

    __slots__ = ("_handle", "_device", "_owned")

    def __init__(self, device=None) -> None:
        index = _index(device)
        handle = int(_library().tp_npu_stream_create(index))
        if not handle:
            raise RuntimeError("creating an NPU stream failed")
        self._handle = handle
        self._device = index
        self._owned = True

    @classmethod
    def _wrap(cls, handle: int, index: int, owned: bool) -> "Stream":
        stream = object.__new__(cls)
        stream._handle = int(handle)
        stream._device = index
        stream._owned = owned
        return stream

    @property
    def npu_stream(self) -> int:
        """Raw ``aclrtStream`` handle."""
        return self._handle

    # The name a generic stream consumer looks for.
    cuda_stream = npu_stream

    @property
    def device(self):
        return tp.device(f"npu:{self._device}")

    @property
    def device_index(self) -> int:
        return self._device

    def synchronize(self) -> None:
        """Block until every work item on this stream has finished."""
        _library().tp_npu_stream_synchronize(self._handle, self._device)

    def query(self) -> bool:
        """Whether every work item on this stream has finished."""
        return bool(_library().tp_npu_stream_query(self._handle, self._device))

    def wait_event(self, event: "Event") -> None:
        """Make every later work item on this stream wait for ``event``."""
        if not isinstance(event, Event):
            raise TypeError("wait_event() expects an Event")
        event.wait(self)

    def wait_stream(self, stream: "Stream") -> None:
        """Make every later work item on this stream wait for ``stream``.

        Only work already submitted to ``stream`` when this returns matters;
        the call itself does not wait.
        """
        self.wait_event(stream.record_event())

    def record_event(self, event: "Event | None" = None) -> "Event":
        """Record ``event`` on this stream, allocating one when omitted."""
        if event is None:
            event = Event()
        event.record(self)
        return event

    def __int__(self) -> int:
        return self._handle

    def __index__(self) -> int:
        return self._handle

    def __eq__(self, other) -> bool:
        if isinstance(other, Stream):
            return self._device == other._device and self._handle == other._handle
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._handle, self._device))

    def __repr__(self) -> str:
        return f"<tensorplay.npu.Stream device=npu:{self._device} npu_stream={self._handle:#x}>"

    def __del__(self) -> None:
        if getattr(self, "_owned", False) and getattr(self, "_handle", 0):
            try:
                _library().tp_npu_stream_destroy(self._handle, self._device)
            except Exception:
                pass
            self._owned = False


def _as_stream(value) -> Stream:
    if isinstance(value, Stream):
        return value
    if isinstance(value, int):
        return Stream._wrap(value, current_device(), False)
    raise TypeError(f"expected a Stream, got {type(value).__name__}")


def default_stream(device=None) -> Stream:
    """The stream a thread starts on for ``device``."""
    index = _index(device)
    handle = int(_library().tp_npu_default_stream(index))
    if not handle:
        raise RuntimeError("the device has no default NPU stream")
    return Stream._wrap(handle, index, False)


def current_stream(device=None) -> Stream:
    """The stream the calling thread submits its work to."""
    index = _index(device)
    handle = int(_library().tp_npu_current_stream(index))
    if not handle:
        raise RuntimeError("the device has no current NPU stream")
    return Stream._wrap(handle, index, False)


def set_stream(stream) -> None:
    """Make ``stream`` the one the calling thread submits its work to."""
    value = _as_stream(stream)
    _library().tp_npu_set_current_stream(value.device_index, value.npu_stream)


def record_stream(tensor, stream=None) -> None:
    """Mark a tensor's storage as used by ``stream``.

    The allocator keeps one free list per stream, so a block freed on one
    stream is not reused by work on another until that work drains.  A tensor
    handed to a second stream must be recorded on it first.  ``stream``
    defaults to the calling thread's current stream.
    """
    device = tensor.device
    if device.type != "npu":
        raise TypeError(f"record_stream() expects an npu tensor, got {device.type}")
    value = current_stream(device) if stream is None else _as_stream(stream)
    base = int(tensor.data_ptr()) - int(tensor.storage_offset()) * int(tensor.element_size())
    _library().tp_npu_record_stream(ctypes.c_void_p(base), value.device_index)


@contextlib.contextmanager
def stream(stream):
    """Run the block on ``stream``, restoring the previous selection after."""
    value = _as_stream(stream)
    previous = current_stream(value.device_index)
    set_stream(value)
    try:
        yield value
    finally:
        set_stream(previous)


def get_device_name(device=None) -> str:
    """SoC name the driver reports for the device, e.g. ``Ascend910B4``."""
    _index(device)
    name = _library().tp_npu_device_name()
    return name.decode() if isinstance(name, bytes) else str(name)


class Event:
    """A marker recorded on a stream, used to order streams and to time work.

    Recording returns immediately; a stream that waits for the event only
    orders later work behind it.  The interval between two events is the time
    the work between them took on the device.

    Arguments:
        enable_timing: every event this runtime creates carries a timestamp.
        blocking: makes :meth:`synchronize` a blocking wait for the host.
        interprocess: accepted for interface compatibility; ignored.
    """

    __slots__ = ("_handle", "_device")

    def __init__(self, enable_timing: bool = False, blocking: bool = False,
                 interprocess: bool = False) -> None:
        del enable_timing, interprocess
        self._handle = int(_library().tp_npu_event_create(1 if blocking else 0))
        self._device = current_device()

    @property
    def device(self):
        return tp.device(f"npu:{self._device}")

    def record(self, stream: "Stream | None" = None) -> None:
        """Mark the point in ``stream`` (the current stream when omitted)."""
        if stream is None:
            _library().tp_npu_event_record(self._handle, self._device)
        else:
            value = _as_stream(stream)
            _library().tp_npu_event_record_on_stream(
                self._handle, value.device_index, value.npu_stream
            )

    def wait(self, stream: "Stream | None" = None) -> None:
        """Make later work wait for this event.

        With no stream the host waits (this returns once the event is
        complete); with one, only later work on that stream is ordered.
        """
        if stream is None:
            self.synchronize()
            return
        value = _as_stream(stream)
        _library().tp_npu_stream_wait_event(
            value.npu_stream, self._handle, value.device_index
        )

    def query(self) -> bool:
        """Whether every work item before the record has finished."""
        return bool(_library().tp_npu_event_query(self._handle))

    def synchronize(self) -> None:
        """Block the host until every work item before the record finished."""
        _library().tp_npu_event_synchronize(self._handle)

    def elapsed_time(self, end: "Event") -> float:
        """Milliseconds between this event and ``end``."""
        return float(_library().tp_npu_event_elapsed_ms(self._handle, end._handle))

    def __del__(self) -> None:
        handle = getattr(self, "_handle", 0)
        if handle:
            try:
                _library().tp_npu_event_destroy(handle)
            except Exception:
                pass
            self._handle = 0


_STAT_FAMILIES = (
    "allocation",
    "segment",
    "active",
    "inactive_split",
    "allocated_bytes",
    "reserved_bytes",
    "active_bytes",
    "inactive_split_bytes",
    "requested_bytes",
)
_STAT_POOLS = ("all", "small_pool", "large_pool")
_STAT_FIELDS = ("current", "peak", "allocated", "freed")


def memory_stats_as_nested_dict(device=None) -> dict:
    """Allocator statistics of a device, grouped by metric and pool."""
    count = int(_library().tp_npu_memory_stat_count())
    out = (ctypes.c_int64 * count)()
    _library().tp_npu_memory_stats(_index(device), out)
    values = list(out)
    position = 0
    result: dict = {}
    for family in _STAT_FAMILIES:
        metrics = {}
        for pool in _STAT_POOLS:
            fields = {}
            for field in _STAT_FIELDS:
                fields[field] = int(values[position])
                position += 1
            metrics[pool] = fields
        result[family] = metrics
    result["num_alloc_retries"] = int(values[position])
    position += 1
    result["num_ooms"] = int(values[position])
    position += 1
    result["max_split_size"] = int(values[position])
    position += 1
    for name in ("oversize_allocations", "oversize_segments"):
        fields = {}
        for field in _STAT_FIELDS:
            fields[field] = int(values[position])
            position += 1
        result[name] = fields
    return result


def memory_stats(device=None) -> dict:
    """Allocator statistics of a device as a flat mapping.

    The keys are dotted paths such as ``"allocated_bytes.all.current"``; the
    nested form is :func:`memory_stats_as_nested_dict`.
    """
    flat: dict = {}

    def flatten(prefix: str, value) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                flatten(f"{prefix}.{key}" if prefix else key, item)
        else:
            flat[prefix] = value

    flatten("", memory_stats_as_nested_dict(device))
    return collections.OrderedDict(sorted(flat.items()))


def memory_allocated(device=None) -> int:
    return memory_stats_as_nested_dict(device)["allocated_bytes"]["all"]["current"]


def memory_reserved(device=None) -> int:
    return memory_stats_as_nested_dict(device)["reserved_bytes"]["all"]["current"]


def max_memory_allocated(device=None) -> int:
    return memory_stats_as_nested_dict(device)["allocated_bytes"]["all"]["peak"]


def max_memory_reserved(device=None) -> int:
    return memory_stats_as_nested_dict(device)["reserved_bytes"]["all"]["peak"]


def reset_peak_memory_stats(device=None) -> None:
    _library().tp_npu_reset_peak_memory_stats(_index(device))


def reset_accumulated_memory_stats(device=None) -> None:
    _library().tp_npu_reset_accumulated_memory_stats(_index(device))


def get_allocator_backend() -> str:
    """Name of the allocator behind the device; this backend is ``native``."""
    return "native"


def empty_cache() -> None:
    """Return cached, unused device memory to the driver."""
    _library().tp_npu_empty_cache()


def empty_pinned_cache() -> None:
    """Return cached, unused pinned host memory to the runtime."""
    _library().tp_npu_empty_pinned_cache()


def mem_get_info(device=None) -> tuple[int, int]:
    """(free, total) bytes on the device, as the driver reports them."""
    return tuple(tp._C._accelerator_getMemoryInfo(_index(device)))


def caching_allocator_alloc(size: int, device=None, stream=None) -> int:
    """Raw allocator block of ``size`` bytes, returned as a pointer value.

    The block is not a tensor; release it with :func:`caching_allocator_delete`.
    """
    del stream  # the block belongs to the caller until it is deleted
    index = _index(device)
    block = tp.empty(size, dtype=tp.uint8, device=f"npu:{index}")
    pointer = int(block.data_ptr())
    _RAW_BLOCKS[pointer] = block
    return pointer


def caching_allocator_delete(pointer: int) -> None:
    """Release a block returned by :func:`caching_allocator_alloc`."""
    _RAW_BLOCKS.pop(int(pointer), None)


_RAW_BLOCKS: dict[int, object] = {}
