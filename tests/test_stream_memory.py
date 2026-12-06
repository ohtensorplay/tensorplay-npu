"""Streams, events and the allocator's bookkeeping on the Ascend backend.

Needs an Ascend device and the CANN toolkit; skipped otherwise.
"""

import os

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(
    os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")
):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)

tensorplay_npu.load()
if not tp.npu.is_available():
    pytest.skip("no NPU device", allow_module_level=True)


# -- streams -----------------------------------------------------------------

def test_current_and_default_stream_are_the_same_at_start():
    current = tp.npu.current_stream()
    default = tp.npu.default_stream()
    assert isinstance(current, tp.npu.Stream)
    assert isinstance(default, tp.npu.Stream)
    assert current == default
    assert int(current) == current.npu_stream
    assert current.device.type == "npu"


def test_a_new_stream_is_selectable_and_restorable():
    default = tp.npu.default_stream()
    stream = tp.npu.Stream()
    try:
        assert stream.query() is True
        tp.npu.set_stream(stream)
        assert tp.npu.current_stream() == stream
        tp.npu.set_stream(default)
        assert tp.npu.current_stream() == default
    finally:
        tp.npu.set_stream(default)


def test_stream_context_restores_the_previous_stream():
    default = tp.npu.current_stream()
    stream = tp.npu.Stream()
    try:
        with tp.npu.stream(stream):
            assert tp.npu.current_stream() == stream
        assert tp.npu.current_stream() == default
    finally:
        stream.synchronize()


def test_work_on_a_user_stream_matches_the_host():
    default = tp.npu.default_stream()
    stream = tp.npu.Stream()
    try:
        with tp.npu.stream(stream):
            a = tp.arange(256, dtype=tp.float32, device="npu").reshape(16, 16)
            result = a @ a
        stream.synchronize()
        host = tp.arange(256, dtype=tp.float32).reshape(16, 16)
        expected = host @ host
        assert (result.cpu() - expected).abs().max().item() == 0.0
    finally:
        tp.npu.set_stream(default)


def test_event_orders_two_streams():
    default = tp.npu.default_stream()
    first = tp.npu.Stream()
    second = tp.npu.Stream()
    try:
        with tp.npu.stream(first):
            value = tp.ones((128, 128), dtype=tp.float32, device="npu")
            ready = first.record_event()
        with tp.npu.stream(second):
            second.wait_event(ready)
            result = value * 2
        second.synchronize()
        assert float(result.cpu().max().item()) == 2.0
    finally:
        tp.npu.set_stream(default)


def test_event_query_and_synchronize():
    event = tp.npu.Event()
    event.record()
    event.synchronize()
    assert event.query() is True


def test_event_elapsed_time_is_non_negative():
    start = tp.npu.Event(enable_timing=True)
    start.record()
    tp.arange(1 << 16, dtype=tp.float32, device="npu").sum()
    end = tp.npu.Event(enable_timing=True)
    end.record()
    end.synchronize()
    assert start.elapsed_time(end) >= 0.0


# -- allocator statistics ----------------------------------------------------

STAT_FAMILIES = (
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
STAT_POOLS = ("all", "small_pool", "large_pool")
STAT_FIELDS = ("current", "peak", "allocated", "freed")


def test_memory_stats_has_the_documented_shape():
    nested = tp.npu.memory_stats_as_nested_dict()
    for family in STAT_FAMILIES:
        assert set(nested[family]) == set(STAT_POOLS)
        for pool in STAT_POOLS:
            assert set(nested[family][pool]) == set(STAT_FIELDS)
    for name in ("oversize_allocations", "oversize_segments"):
        assert set(nested[name]) == set(STAT_FIELDS)
    assert {"num_alloc_retries", "num_ooms", "max_split_size"} <= set(nested)

    flat = tp.npu.memory_stats()
    assert len(flat) == 119
    assert flat["allocated_bytes.all.current"] == nested["allocated_bytes"]["all"]["current"]
    assert flat["requested_bytes.all.current"] == nested["requested_bytes"]["all"]["current"]
    assert list(flat) == sorted(flat)


def test_small_requests_share_one_segment():
    tp.npu.empty_cache()
    before = tp.npu.memory_stats_as_nested_dict()
    first = tp.empty(32, dtype=tp.uint8, device="npu")
    one = tp.npu.memory_stats_as_nested_dict()
    second = tp.empty(32, dtype=tp.uint8, device="npu")
    two = tp.npu.memory_stats_as_nested_dict()

    allocated = two["allocated_bytes"]["all"]["current"] - before["allocated_bytes"]["all"]["current"]
    requested = two["requested_bytes"]["all"]["current"] - before["requested_bytes"]["all"]["current"]
    assert allocated == 2 * 512
    assert requested == 64
    # The second small request comes from the free tail of the first
    # segment, so the driver is not asked for memory again.
    assert two["reserved_bytes"]["all"]["current"] == one["reserved_bytes"]["all"]["current"]
    del first, second
    tp.npu.synchronize()


def test_freeing_and_reallocating_the_same_size_reuses_the_segment():
    tp.npu.empty_cache()
    base = tp.npu.memory_reserved()
    block = tp.empty(4 << 20, dtype=tp.uint8, device="npu")
    reserved_after_first = tp.npu.memory_reserved()
    assert reserved_after_first - base >= (4 << 20)
    del block
    tp.npu.synchronize()
    again = tp.empty(4 << 20, dtype=tp.uint8, device="npu")
    assert tp.npu.memory_reserved() == reserved_after_first
    del again
    tp.npu.synchronize()


def test_a_large_segment_can_serve_a_smaller_large_request():
    tp.npu.empty_cache()
    base = tp.npu.memory_reserved()
    block = tp.empty(2 << 20, dtype=tp.uint8, device="npu")
    reserved_after_first = tp.npu.memory_reserved()
    del block
    tp.npu.synchronize()
    # 1.5 MiB is in the same pool and splits the freed 2 MiB segment.
    smaller = tp.empty(3 << 19, dtype=tp.uint8, device="npu")
    assert tp.npu.memory_reserved() == reserved_after_first
    del smaller
    tp.npu.synchronize()


def test_reset_peak_and_accumulated_stats():
    tp.npu.empty_cache()
    tp.npu.reset_peak_memory_stats()
    assert tp.npu.max_memory_allocated() == tp.npu.memory_allocated()
    tp.npu.reset_accumulated_memory_stats()
    stats = tp.npu.memory_stats_as_nested_dict()
    assert stats["allocation"]["all"]["allocated"] == 0
    assert stats["allocation"]["all"]["freed"] == 0


def test_allocator_backend_is_reported():
    assert tp.npu.get_allocator_backend() == "native"


def test_caching_allocator_alloc_and_delete():
    pointer = tp.npu.caching_allocator_alloc(4096)
    assert pointer != 0
    tp.npu.caching_allocator_delete(pointer)
    # Deleting twice is a no-op.
    tp.npu.caching_allocator_delete(pointer)

# -- pinned host memory ------------------------------------------------------

def _pin_or_skip(tensor):
    try:
        return tensor.pin_memory()
    except RuntimeError as error:
        pytest.skip(f"the installed core predates the pinned host allocator: {error}")


def test_pin_memory_is_reported_and_preserves_values():
    host = tp.arange(8, dtype=tp.float32)
    assert host.is_pinned() is False
    pinned = _pin_or_skip(host)
    assert pinned.is_pinned() is True
    assert pinned.device.type == "cpu"
    assert pinned.tolist() == host.tolist()


def test_pinned_blocks_are_reused():
    nbytes = (1 << 20) + 4096
    first = _pin_or_skip(tp.empty(nbytes, dtype=tp.uint8))
    address = first.data_ptr()
    del first
    second = _pin_or_skip(tp.empty(nbytes, dtype=tp.uint8))
    assert second.data_ptr() == address
    del second
    tp.npu.empty_pinned_cache()


def test_a_pinned_source_transfers_with_non_blocking():
    host = tp.arange(1024, dtype=tp.float32)
    pinned = _pin_or_skip(host)
    device = pinned.to("npu", non_blocking=True)
    tp.npu.synchronize()
    assert device.to("cpu").tolist() == host.tolist()


def test_an_unpinned_source_still_transfers_correctly():
    host = tp.arange(16, dtype=tp.float32)
    assert host.is_pinned() is False
    device = host.to("npu", non_blocking=True)
    assert device.to("cpu").tolist() == host.tolist()


# -- cross-stream recording --------------------------------------------------

def test_record_stream_is_available_on_npu_tensors():
    tensor = tp.empty(4, dtype=tp.float32, device="npu")
    assert hasattr(tp.npu, "record_stream")
    assert hasattr(tensor, "record_stream")
    stream = tp.npu.current_stream()
    tensor.record_stream(stream)
    tensor.record_stream(stream)  # recording the same stream twice is a no-op


def test_record_stream_defers_reuse_until_the_stream_drains():
    tp.npu.empty_cache()
    stream = tp.npu.Stream()
    with tp.npu.stream(stream):
        work = tp.arange(1 << 22, dtype=tp.float32, device="npu")
        for _ in range(32):
            work = work + 1

    block = tp.empty(32 << 20, dtype=tp.uint8, device="npu")
    reserved = tp.npu.memory_reserved()
    tp.npu.record_stream(block, stream)
    del block
    busy = stream.query() is False
    replacement = tp.empty(32 << 20, dtype=tp.uint8, device="npu")
    if busy:
        # The freed block is still read by the other stream, so the allocator
        # had to reserve a second segment instead of handing it out again.
        assert tp.npu.memory_reserved() > reserved
    drained = tp.npu.memory_reserved()

    stream.synchronize()
    del replacement
    another = tp.empty(32 << 20, dtype=tp.uint8, device="npu")
    # Once the stream has drained, the recorded block is reusable, so the
    # reserved total stays where it was.
    assert tp.npu.memory_reserved() == drained
    del another, work
    tp.npu.synchronize()
