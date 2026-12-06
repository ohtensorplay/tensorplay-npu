#pragma once

#include <cstdint>

#include "Allocator.h"

namespace tensorplay {
namespace npu {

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
// their own.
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
// binding maps the values to their names.  The order is, for each of
// allocation, segment, active, inactive_split, allocated_bytes,
// reserved_bytes, active_bytes, inactive_split_bytes and requested_bytes, the
// pools all, small_pool and large_pool, and for each the current, peak,
// accumulated and freed value; then num_alloc_retries, num_ooms and
// max_split_size; then the same four values for oversize_allocations and
// oversize_segments.
void write_memory_stats(int index, int64_t* out);

// The backend's allocator (also registered for DeviceType::PrivateUse1).
Allocator* allocator();

MemoryStats memory_stats(int index);
void reset_peak_memory_stats(int index);
void reset_accumulated_memory_stats(int index);
// Return every cached, unused segment to the driver.
void empty_cache();

// Record that the allocation based at ``base`` is used by the stream the
// calling thread submits to on ``index``.  The block is then reused only
// after that stream's work has drained.
void record_stream(int index, void* base);

} // namespace npu
} // namespace tensorplay