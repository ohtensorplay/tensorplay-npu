#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "Allocator.h"

namespace tensorplay {
namespace npu {

struct DeferredReady;

// Identifier of a graph / private memory pool (0 = default global pool).
using MemPoolId = uint64_t;

// One counter of the allocator's statistics: the value now, the highest it
// has been, everything it has counted up over the process's life and the
// amount counted back down.  The four numbers are the four fields a memory
// report carries for every metric.
struct Stat {
    int64_t current = 0;
    int64_t peak = 0;
    int64_t accumulated = 0;
    int64_t freed = 0;

    void increase(int64_t value) {
        current += value;
        accumulated += value;
        if (current > peak) peak = current;
    }
    void decrease(int64_t value) {
        current -= value;
        freed += value;
    }
    void reset_accumulated() {
        accumulated = 0;
        freed = 0;
    }
    void reset_peak() { peak = current; }
};

// The metrics one memory pool reports.  A pool holds blocks of a size class:
// small requests share fixed 2 MiB segments, large ones get a segment of
// their own (or expandable VMM segments when enabled).
struct PoolStats {
    Stat allocation;           // number of live blocks
    Stat segment;              // number of segments taken from the driver
    Stat active;               // number of live blocks (same as allocation)
    Stat inactive_split;       // free blocks produced by splitting a segment
    Stat allocated_bytes;      // bytes held by live blocks
    Stat reserved_bytes;       // bytes taken from the driver
    Stat active_bytes;         // bytes held by live blocks (same as allocated)
    Stat inactive_split_bytes; // bytes of the free split blocks
    Stat requested_bytes;      // bytes callers asked for
};

// Statistics of one device.  ``all`` is what the two pools add up to.
struct MemoryStats {
    PoolStats all;
    PoolStats small_pool;
    PoolStats large_pool;
    int64_t num_alloc_retries = 0;  // allocations that emptied the cache first
    int64_t num_ooms = 0;           // allocations that ran out of memory
    // SIZE_MAX: every block that can be split may be split.  Reported as -1.
    int64_t max_split_size = -1;
    Stat oversize_allocations;
    Stat oversize_segments;
};

// Number of int64 values ``write_memory_stats`` fills.
constexpr int kMemoryStatCount = 119;

// Fills ``out`` with the device's statistics in a fixed order; the Python
// binding maps the values to their names.
void write_memory_stats(int index, int64_t* out);

// The backend's allocator (also registered for DeviceType::PrivateUse1).
Allocator* allocator();

MemoryStats memory_stats(int index);
void reset_peak_memory_stats(int index);
void reset_accumulated_memory_stats(int index);
// Return every cached, unused segment (not pinned by an active MemPool) to the driver.
void empty_cache();
void empty_cache_device(int index);

// Record that the allocation based at ``base`` is used by ``stream`` (or the
// calling thread's current stream on ``index``).  The block is then reused
// only after that stream's work has drained.
void record_stream(int index, void* base);
void record_stream_on(int index, void* base, void* stream);
void record_deferred_use(int index, void* base, std::shared_ptr<DeferredReady> ready);

// Notify the allocator that ``stream`` on ``index`` has been synchronized and
// is about to be destroyed, so deferred frees never record events on a stale
// stream handle (e.g. arbitrary GC / interpreter-exit ordering).
void on_stream_destroyed(int index, void* stream);

// Private memory pools (used by ACLGraph capture and tp.npu.MemPool).
MemPoolId next_mem_pool_id();
void begin_allocate_to_pool(int index, MemPoolId pool_id);
void end_allocate_to_pool(int index, MemPoolId pool_id);
void release_mem_pool(int index, MemPoolId pool_id);
int64_t mem_pool_use_count(int index, MemPoolId pool_id);
MemPoolId current_mem_pool(int index);

// True when expandable VMM segments (TP_NPU_ALLOC_CONF=expandable_segments:True)
// are enabled.
bool expandable_segments_enabled();

// Raw caching-allocator blocks for workspaces and Triton-Ascend scratch buffers.
// Honors the calling thread's current stream and active MemPool.
void* raw_alloc(size_t nbytes, int index);
void raw_delete(void* ptr);

} // namespace npu
} // namespace tensorplay
