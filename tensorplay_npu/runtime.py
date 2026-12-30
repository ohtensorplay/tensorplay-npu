"""``tensorplay.npu``: devices, streams, events, ACLGraph, MemPool, P2P, and memory stats."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import dataclasses
import sys

import tensorplay as tp

from . import _library

__all__ = [
    "Event",
    "Graph",
    "MemPool",
    "NPUGraph",
    "Stream",
    "caching_allocator_alloc",
    "caching_allocator_delete",
    "can_device_access_peer",
    "current_device",
    "current_stream",
    "default_stream",
    "device",
    "device_count",
    "empty_cache",
    "empty_pinned_cache",
    "get_allocator_backend",
    "get_device_capability",
    "get_device_name",
    "get_device_properties",
    "get_rng_state",
    "get_rng_state_all",
    "graph",
    "graph_pool_handle",
    "init",
    "initial_seed",
    "ipc_collect",
    "is_available",
    "is_bf16_supported",
    "is_current_stream_capturing",
    "is_initialized",
    "make_graphed_callables",
    "manual_seed",
    "manual_seed_all",
    "max_memory_allocated",
    "max_memory_reserved",
    "mem_get_info",
    "memory_allocated",
    "memory_reserved",
    "memory_stats",
    "memory_stats_as_nested_dict",
    "memory_summary",
    "record_stream",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "seed",
    "seed_all",
    "set_device",
    "set_per_process_memory_fraction",
    "set_rng_state",
    "set_rng_state_all",
    "set_stream",
    "stream",
    "synchronize",
    "use_mem_pool",
]


def _check_status(status: int, action: str) -> None:
    if status != 0:
        raw = _library().tp_npu_last_error()
        detail = raw.decode("utf-8", "replace") if raw else "unknown NPU runtime error"
        raise RuntimeError(f"{action} failed: {detail}")


def is_available() -> bool:
    return tp._C._privateuse1_is_available()


def is_initialized() -> bool:
    return True


def init() -> None:
    """Ensure the Ascend NPU runtime is initialized."""
    if is_available():
        current_device()


def is_bf16_supported(including_emulation: bool = True) -> bool:
    """Whether the current Ascend NPU supports native BF16 arithmetic."""
    del including_emulation
    if not is_available():
        return False
    name = get_device_name().upper()
    # Ascend 910B / 910C / A2 / A3 (910_93*) and 310P+ support native BF16.
    return not ("910A" in name or name == "ASCEND910")


@dataclasses.dataclass(frozen=True)
class _NpuDeviceProperties:
    """Device properties reported for an Ascend NPU chip."""

    name: str
    total_memory: int
    multi_processor_count: int
    major: int
    minor: int
    is_integrated: bool = False
    is_multi_gpu_board: bool = False


def get_device_capability(device=None) -> tuple[int, int]:
    """Return ``(major, minor)`` architecture capability tuple for the NPU."""
    name = get_device_name(device).upper()
    if "910_93" in name or "910C" in name or "A3" in name:
        return (9, 3)
    if "910B" in name or "A2" in name:
        return (9, 2)
    return (9, 0)


def get_device_properties(device=None) -> _NpuDeviceProperties:
    """Return device name, total HBM bytes, core count, and capability."""
    idx = _index(device)
    name = get_device_name(idx)
    _, total_mem = mem_get_info(idx)
    major, minor = get_device_capability(idx)
    # Ascend 910C/A3 exposes 24 cube + 48 vector cores per chip (20-24 AIC).
    upper = name.upper()
    cores = 24 if ("910_93" in upper or "910C" in upper or "910B" in upper) else 32
    return _NpuDeviceProperties(
        name=name,
        total_memory=int(total_mem),
        multi_processor_count=cores,
        major=major,
        minor=minor,
        is_integrated=False,
        is_multi_gpu_board=("910_93" in upper or "910C" in upper),
    )


# ---------------------------------------------------------------------------
# Deterministic RNG state & seeding (wired to the active native generator)
# ---------------------------------------------------------------------------


def manual_seed(seed: int) -> None:
    """Seed the NPU random number generator deterministically."""
    tp.manual_seed(int(seed))


def manual_seed_all(seed: int) -> None:
    """Seed the NPU random number generator on all NPU devices."""
    tp.manual_seed(int(seed))


def seed() -> int:
    """Set the NPU RNG seed to a fresh non-deterministic value and return it."""
    return int(tp.seed())


def seed_all() -> int:
    """Set the NPU RNG seed on all devices to a fresh value and return it."""
    return int(tp.seed())


def initial_seed() -> int:
    """Return the current initial seed of the NPU RNG."""
    return int(tp.initial_seed())


def get_rng_state(device=None):
    """Return the NPU RNG state as a ``ByteTensor``."""
    _index(device)
    return tp.get_rng_state()


def set_rng_state(new_state, device=None) -> None:
    """Restore the NPU RNG state from a ``ByteTensor``."""
    _index(device)
    tp.set_rng_state(new_state)


def get_rng_state_all() -> list:
    """Return a list of RNG state tensors, one per available NPU device."""
    n = device_count() if is_available() else 0
    return [get_rng_state(i) for i in range(n)]


def set_rng_state_all(new_states) -> None:
    """Restore the NPU RNG state across all available NPU devices."""
    for i, state in enumerate(new_states):
        set_rng_state(state, i)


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


def can_device_access_peer(device, peer_device) -> bool:
    """Whether ``device`` can directly access memory on ``peer_device`` via P2P (HCCS)."""
    return bool(
        _library().tp_npu_can_device_access_peer(_index(device), _index(peer_device))
    )


class Stream:
    """A linear sequence of work on one Ascend NPU device."""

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

    # Generic accelerator stream alias.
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
        """Make every later work item on this stream wait for ``stream``."""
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
            self._owned = False
            if sys.is_finalizing():
                return
            try:
                _library().tp_npu_stream_destroy(self._handle, self._device)
            except Exception:
                pass


def _as_stream(value) -> Stream:
    if isinstance(value, Stream):
        return value
    if isinstance(value, int):
        return Stream._wrap(value, current_device(), False)
    raise TypeError(f"expected a Stream, got {type(value).__name__}")


def _stream_handle(value) -> int:
    if value is None:
        return 0
    if isinstance(value, Stream):
        return value.npu_stream
    if isinstance(value, int):
        return int(value)
    handle = getattr(value, "npu_stream", getattr(value, "cuda_stream", None))
    if handle is not None:
        return int(handle)
    raise TypeError(f"expected a Stream, int, or None; got {type(value).__name__}")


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
    """Mark a tensor's storage as used by ``stream``."""
    device = tensor.device
    if device.type != "npu":
        raise TypeError(f"record_stream() expects an npu tensor, got {device.type}")
    value = current_stream(device) if stream is None else _as_stream(stream)
    base = int(tensor.data_ptr()) - int(tensor.storage_offset()) * int(tensor.element_size())
    _library().tp_npu_record_stream_on(
        ctypes.c_void_p(base), value.device_index, value.npu_stream
    )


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
    """SoC name the driver reports for the device, e.g. ``Ascend910_9382``."""
    _index(device)
    name = _library().tp_npu_device_name()
    return name.decode() if isinstance(name, bytes) else str(name)


class Event:
    """A marker recorded on a stream, used to order streams and to time work."""

    __slots__ = ("_handle", "_device")

    def __init__(
        self,
        enable_timing: bool = False,
        blocking: bool = False,
        interprocess: bool = False,
    ) -> None:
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
        """Make later work wait for this event."""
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
            self._handle = 0
            if sys.is_finalizing():
                return
            try:
                _library().tp_npu_event_destroy(handle)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Private memory pools & native ACLGraph (aclmdlRI)
# ---------------------------------------------------------------------------


def graph_pool_handle(device=None) -> tuple[int, int]:
    """Return an opaque ``(pool_id, device_index)`` handle for sharing a graph pool."""
    pool_id = int(_library().tp_npu_next_mem_pool_id())
    return (pool_id, _index(device))


class MemPool:
    """Private memory pool managed by the Ascend caching allocator.

    Allocations routed into a ``MemPool`` (either via :func:`use_mem_pool` or
    ``NPUGraph`` capture) stay isolated from the default global pool so tensors
    captured inside an ACLGraph are never overwritten by non-graph streams.
    """

    def __init__(
        self,
        allocator=None,
        use_on_oom: bool = False,
        no_split: bool = False,
        device=None,
    ) -> None:
        self._allocator = allocator
        self._use_on_oom = bool(use_on_oom)
        self._no_split = bool(no_split)
        self._device = _index(device)
        self._pool_id = int(_library().tp_npu_next_mem_pool_id())

    @property
    def id(self) -> tuple[int, int]:
        """``(pool_id, device_index)`` identifier of this pool."""
        return (self._pool_id, self._device)

    @property
    def allocator(self):
        return self._allocator

    def use_count(self) -> int:
        """Active reference count of this pool."""
        return int(_library().tp_npu_mem_pool_use_count(self._device, self._pool_id))

    def __repr__(self) -> str:
        return f"<tensorplay.npu.MemPool id={self._pool_id} device=npu:{self._device}>"


@contextlib.contextmanager
def use_mem_pool(pool: MemPool, device=None):
    """Route current-thread NPU allocations to ``pool`` within the block."""
    pool_id, pool_device = _resolve_pool_pair(pool, device)
    if pool_id == 0:
        raise ValueError("use_mem_pool() requires a valid MemPool or pool handle")
    lib = _library()
    _check_status(
        lib.tp_npu_begin_allocate_to_pool(pool_device, pool_id),
        "begin_allocate_to_pool",
    )
    try:
        yield
    finally:
        lib.tp_npu_end_allocate_to_pool(pool_device, pool_id)
        lib.tp_npu_release_mem_pool(pool_device, pool_id)


def _resolve_pool_pair(pool, device=None) -> tuple[int, int]:
    dev = _index(device)
    if pool is None:
        return (0, dev)
    if isinstance(pool, NPUGraph):
        return pool.pool()
    if isinstance(pool, MemPool):
        return pool.id
    if isinstance(pool, int):
        return (int(pool), dev)
    if isinstance(pool, (tuple, list)) and len(pool) >= 1 and isinstance(pool[0], int):
        pool_dev = int(pool[1]) if len(pool) >= 2 and isinstance(pool[1], int) else dev
        return (int(pool[0]), pool_dev)
    pool_attr = getattr(pool, "pool", None)
    if callable(pool_attr):
        return _resolve_pool_pair(pool_attr(), device)
    id_attr = getattr(pool, "id", None)
    if isinstance(id_attr, (tuple, list)) and len(id_attr) >= 1 and isinstance(id_attr[0], int):
        pool_dev = int(id_attr[1]) if len(id_attr) >= 2 and isinstance(id_attr[1], int) else dev
        return (int(id_attr[0]), pool_dev)
    raise TypeError(
        "pool must be None, a pool handle from graph_pool_handle(), a MemPool, "
        f"or another NPUGraph; got {type(pool).__name__}"
    )


def _resolve_pool_id(pool) -> int:
    return _resolve_pool_pair(pool)[0]


def is_current_stream_capturing(device=None) -> bool:
    """Return True if ACLGraph capture is active on the current stream."""
    return bool(_library().tp_npu_is_current_stream_capturing(_index(device)))


class NPUGraph:
    """Native CANN 9.2+ ACLGraph (``aclmdlRI``) capture and replay wrapper.

    Compatible with both ``tp.npu.NPUGraph`` and ``tp.accelerator.Graph``.
    """

    def __init__(self) -> None:
        handle = int(_library().tp_npu_graph_create())
        if not handle:
            _check_status(1, "NPUGraph create")
        self._handle = handle

    def capture_begin(
        self,
        pool=None,
        capture_error_mode: str = "global",
        stream=None,
    ) -> None:
        """Begin ACLGraph capture on ``stream`` (or current stream if ``None``)."""
        pool_id = _resolve_pool_id(pool)
        mode_bytes = str(capture_error_mode).encode("utf-8")
        stream_h = _stream_handle(stream)
        _check_status(
            _library().tp_npu_graph_capture_begin(
                self._handle, pool_id, mode_bytes, stream_h
            ),
            "NPUGraph.capture_begin",
        )

    def capture_end(self) -> None:
        """Finish ACLGraph capture and compile the ``aclmdlRI`` executable."""
        _check_status(
            _library().tp_npu_graph_capture_end(self._handle),
            "NPUGraph.capture_end",
        )

    def instantiate(self) -> None:
        """Verify the captured executable is ready (eagerly built at ``capture_end``)."""
        _check_status(
            _library().tp_npu_graph_instantiate(self._handle),
            "NPUGraph.instantiate",
        )

    def replay(self, stream=None) -> None:
        """Replay the captured ACLGraph on ``stream`` (or the current stream)."""
        stream_h = _stream_handle(stream)
        _check_status(
            _library().tp_npu_graph_replay(self._handle, stream_h),
            "NPUGraph.replay",
        )

    def update(self) -> None:
        """Invoke ``aclmdlRIUpdate`` on the captured graph."""
        _check_status(
            _library().tp_npu_graph_update(self._handle),
            "NPUGraph.update",
        )

    def reset(self) -> None:
        """Destroy the captured ``aclmdlRI`` and release its memory pool reference."""
        handle = getattr(self, "_handle", 0)
        if not handle:
            return
        _check_status(_library().tp_npu_graph_reset(handle), "NPUGraph.reset")

    def pool(self) -> tuple[int, int]:
        """Opaque ``(pool_id, device_index)`` of this graph's private memory pool."""
        lib = _library()
        pid = int(lib.tp_npu_graph_pool_id(self._handle))
        dev = int(lib.tp_npu_graph_device(self._handle))
        if dev < 0:
            dev = current_device()
        return (pid, dev)

    @property
    def pool_id(self) -> int:
        """Numeric allocator pool id this graph captured into."""
        return int(_library().tp_npu_graph_pool_id(self._handle))

    def enable_debug_mode(self) -> None:
        """Enable verbose JSON graph dump diagnostics."""
        _check_status(
            _library().tp_npu_graph_enable_debug_mode(self._handle),
            "NPUGraph.enable_debug_mode",
        )

    def debug_dump(self, debug_path: str, verbose: bool = False) -> None:
        """Dump captured ACLGraph task structure as JSON to ``debug_path``."""
        _check_status(
            _library().tp_npu_graph_debug_dump(
                self._handle, str(debug_path).encode("utf-8"), 1 if verbose else 0
            ),
            "NPUGraph.debug_dump",
        )

    def __del__(self) -> None:
        handle = getattr(self, "_handle", 0)
        if handle:
            self._handle = 0
            if sys.is_finalizing():
                return
            try:
                _library().tp_npu_graph_destroy(handle)
            except Exception:
                pass


# Alias required so ``tp.accelerator.Graph()`` resolves automatically on NPU.
Graph = NPUGraph


@contextlib.contextmanager
def graph(
    npu_graph: NPUGraph,
    pool=None,
    stream: Stream | int | None = None,
    capture_error_mode: str = "global",
):
    """Context manager that captures NPU operations into ``npu_graph``.

    If ``stream`` is provided, switches the current stream to ``stream`` for
    the duration of the capture and restores the previous stream on exit.
    """
    target = getattr(npu_graph, "_graph", npu_graph)
    if not isinstance(target, NPUGraph):
        raise TypeError(
            f"npu_graph must be a tensorplay.npu.NPUGraph; got {type(npu_graph).__name__}"
        )
    if stream is not None:
        capture_stream = _as_stream(stream)
        previous = current_stream(capture_stream.device_index)
        set_stream(capture_stream)
        switched = True
    else:
        capture_stream = current_stream()
        previous = None
        switched = False

    try:
        target.capture_begin(
            pool=pool,
            capture_error_mode=capture_error_mode,
            stream=capture_stream,
        )
        try:
            yield npu_graph
        finally:
            target.capture_end()
    finally:
        if switched and previous is not None:
            set_stream(previous)


# ---------------------------------------------------------------------------
# Memory statistics & caching allocator helpers
# ---------------------------------------------------------------------------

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
    """Allocator statistics of a device as a flat mapping."""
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
    """Name of the allocator behind the device (``native`` or ``native_vmm``)."""
    if int(_library().tp_npu_expandable_segments_enabled()):
        return "native_vmm"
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
    """Raw caching-allocator block of ``size`` bytes, returned as a pointer value.

    Backed directly by ``tp_npu_raw_alloc`` so it honors active ``MemPool``s
    and avoids Python tensor wrapper overhead.  Release with
    :func:`caching_allocator_delete`.
    """
    del stream
    nbytes = int(size)
    if nbytes <= 0:
        return 0
    ptr = _library().tp_npu_raw_alloc(nbytes, _index(device))
    if not ptr:
        _check_status(1, "caching_allocator_alloc")
    return int(ptr)


def caching_allocator_delete(pointer: int) -> None:
    """Release a raw block returned by :func:`caching_allocator_alloc`."""
    addr = int(pointer)
    if addr:
        _library().tp_npu_raw_delete(ctypes.c_void_p(addr))


_MEMORY_FRACTIONS: dict[int, float] = {}


def set_per_process_memory_fraction(fraction: float, device=None) -> None:
    """Record a soft per-process HBM budget fraction ``(0.0, 1.0]`` for ``device``."""
    frac = float(fraction)
    if not (0.0 <= frac <= 1.0):
        raise ValueError(f"Invalid memory fraction {fraction}; must be in [0.0, 1.0]")
    _MEMORY_FRACTIONS[_index(device)] = frac


def ipc_collect() -> None:
    """Trigger collection of unused inter-process / cached NPU allocations."""
    empty_cache()


def _format_size(num_bytes: int) -> str:
    n = int(num_bytes)
    for unit, scale in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if abs(n) >= scale:
            return f"{n / scale:.2f} {unit}"
    return f"{n} B"


def memory_summary(device=None, abbreviated: bool = False) -> str:
    """Return a human-readable summary of NPU allocator statistics."""
    idx = _index(device)
    stats = memory_stats_as_nested_dict(idx)
    free_b, total_b = mem_get_info(idx)
    backend = get_allocator_backend()
    lines = [
        "|===========================================================================|",
        f"|          TensorPlay NPU Memory Summary (npu:{idx}, backend={backend})          |",
        "|---------------------------------------------------------------------------|",
        f"|  Device: {get_device_name(idx)} | HBM Free: "
        f"{_format_size(free_b)} / {_format_size(total_b)}",
        "|---------------------------------------------------------------------------|",
        "| Metric                     | Current       | Peak          | Alloc / Free |",
        "|----------------------------|---------------|---------------|--------------|",
    ]
    families = (
        ("allocated_bytes", "Allocated memory"),
        ("active_bytes", "Active memory"),
        ("reserved_bytes", "Reserved memory"),
        ("requested_bytes", "Requested memory"),
    ) if abbreviated else (
        ("allocated_bytes", "Allocated memory"),
        ("active_bytes", "Active memory"),
        ("reserved_bytes", "Reserved memory"),
        ("inactive_split_bytes", "Inactive split"),
        ("requested_bytes", "Requested memory"),
    )
    for key, label in families:
        row = stats[key]["all"]
        lines.append(
            f"| {label:26s} | {_format_size(row['current']):13s} | "
            f"{_format_size(row['peak']):13s} | {row['allocated']} / {row['freed']}"
        )
    lines.append(
        f"| Alloc retries / OOMs       | {stats['num_alloc_retries']} / {stats['num_ooms']}"
    )
    lines.append(
        "|===========================================================================|"
    )
    return "\n".join(lines)


def make_graphed_callables(
    callables,
    sample_args,
    num_warmup_iters: int = 3,
    allow_unused_input: bool = False,
    pool=None,
):
    """Capture one or more NPU callables into replayable ``NPUGraph`` wrappers."""
    del allow_unused_input
    single = callable(callables)
    fn_list = (callables,) if single else tuple(callables)
    args_list = (sample_args,) if single else tuple(sample_args)
    if len(fn_list) != len(args_list):
        raise ValueError("callables and sample_args must have the same length")
    shared_pool = pool if pool is not None else graph_pool_handle()
    wrapped = []
    for fn, sargs in zip(fn_list, args_list):
        static_args = tuple(
            a.detach().clone() if isinstance(a, tp.Tensor) else a for a in sargs
        )
        for _ in range(max(1, int(num_warmup_iters))):
            _ = fn(*static_args)
        synchronize()
        g = NPUGraph()
        with graph(g, pool=shared_pool):
            static_out = fn(*static_args)
        synchronize()

        def _make_runner(captured_graph, buf_in, buf_out):
            def _runner(*new_args):
                for dst, src in zip(buf_in, new_args):
                    if isinstance(dst, tp.Tensor) and isinstance(src, tp.Tensor):
                        dst.copy_(src)
                captured_graph.replay()
                return buf_out
            return _runner

        wrapped.append(_make_runner(g, static_args, static_out))
    return wrapped[0] if single else tuple(wrapped)
