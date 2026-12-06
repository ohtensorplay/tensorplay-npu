// Caching allocator for Ascend device memory.
//
// aclrtMalloc and aclrtFree are slow, and a free must not race work still
// queued for the block, so memory is taken from the driver in segments and
// handed out again as blocks.  Blocks are tracked per stream: a block freed
// while one stream is current returns to that stream's pool and is reused
// only by work on the same stream, where program order already orders the
// reuse behind every kernel that read it.  Work on another stream reaches
// the block only through an event the caller records, so a per-stream pool is
// what keeps reuse safe.
//
// A request is rounded to 512 bytes.  Requests up to 1 MiB share 2 MiB
// segments, requests between 1 and 10 MiB share 20 MiB segments, and larger
// ones get a segment rounded to 2 MiB; a segment is split into a block for
// the request and a free tail.  When a block is freed it coalesces with a
// free neighbour, so a segment that becomes idle again is one whole free
// block.  When the device runs out of memory the cache is returned to the
// driver and the allocation retried once; both attempts are counted.
//
// The numbers reported are those of the two pools: what live blocks hold
// (allocated_bytes), what was taken from the driver (reserved_bytes), what
// callers asked for (requested_bytes) and the free blocks a split left
// behind (inactive_split, inactive_split_bytes).

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "Allocator.h"
#include "AscendAllocator.h"
#include "AscendRuntime.h"
#include "Profiler.h"

namespace tensorplay {
namespace npu {

namespace {

constexpr int kMaxDevices = 64;
constexpr size_t kMB = size_t(1) << 20;
// Requests up to this size share a 2 MiB segment.
constexpr size_t kSmallSize = kMB;
constexpr size_t kSmallBuffer = 2 * kMB;
constexpr size_t kMinBlockSize = 512;
// Requests between kMinLargeAlloc and a larger size get a 20 MiB segment.
constexpr size_t kMinLargeAlloc = 10 * kMB;
constexpr size_t kLargeSegment = 20 * kMB;
constexpr size_t kRoundLarge = 2 * kMB;

size_t round_size(size_t nbytes) {
    if (nbytes < kMinBlockSize) return kMinBlockSize;
    return (nbytes + kMinBlockSize - 1) / kMinBlockSize * kMinBlockSize;
}

// Segment a request of ``size`` bytes (already rounded) is taken from.
size_t segment_size(size_t size) {
    if (size <= kSmallSize) return kSmallBuffer;
    if (size < kMinLargeAlloc) return kLargeSegment;
    return (size + kRoundLarge - 1) / kRoundLarge * kRoundLarge;
}

bool is_small_request(size_t size) { return size <= kSmallSize; }

// What one allocation's release needs to find its block again.  The address
// ``ctx`` of a DataPtr is this object, not the block itself, because a block
// moves when its neighbours coalesce.
struct Handle {
    int device;
    size_t requested;
    void* segment;  // Segment*, opaque here to keep the layout simple
    size_t offset;
};

struct Block {
    size_t size = 0;
    bool free = true;
    size_t requested = 0;
};

struct Segment {
    char* base = nullptr;
    size_t size = 0;
    int device = 0;
    aclrtStream stream = nullptr;
    bool small = true;
    std::map<size_t, Block> blocks;  // offset -> block
    // The inactive-split numbers this segment last contributed to its pool;
    // every mutation adjusts the pool by the difference.
    int64_t reported_inactive = 0;
    int64_t reported_inactive_bytes = 0;
};

struct DevicePool {
    std::vector<std::unique_ptr<Segment>> segments;
    MemoryStats stats;
};

// Add ``value`` (negative for a decrease) to one metric of one pool, keeping
// the aggregate in step.
void bump(MemoryStats& stats, bool small, Stat PoolStats::*member, int64_t value) {
    PoolStats& pool = small ? stats.small_pool : stats.large_pool;
    if (value >= 0) {
        (pool.*member).increase(value);
        (stats.all.*member).increase(value);
    } else {
        (pool.*member).decrease(-value);
        (stats.all.*member).decrease(-value);
    }
}

class CachingAllocator final : public Allocator {
public:
    DataPtr allocate(size_t nbytes) const override {
        return allocate(nbytes, Device(DeviceType::PrivateUse1, current_device()));
    }

    DataPtr allocate(size_t nbytes, const Device& device) const override {
        const int index = index_of(device);
        const Device placed(DeviceType::PrivateUse1, index);
        if (nbytes == 0) return DataPtr(nullptr, nullptr, &release, placed);
        const size_t radix = round_size(nbytes);
        const aclrtStream s = current_stream(index);
        Handle* handle = take(index, radix, nbytes, s);
        prof::mem_record_alloc(handle->segment ? block_ptr(*handle) : nullptr,
                               static_cast<int64_t>(nbytes), /*cuda=*/true, index,
                               reinterpret_cast<int64_t>(s));
        return DataPtr(block_ptr(*handle), handle, &release, placed);
    }

    MemoryStats stats(int index) {
        std::lock_guard<std::mutex> lock(mutex_);
        return pools_.at(index).stats;
    }

    void reset_peak(int index) {
        std::lock_guard<std::mutex> lock(mutex_);
        MemoryStats& st = pools_.at(index).stats;
        reset_peak(st.all);
        reset_peak(st.small_pool);
        reset_peak(st.large_pool);
        st.oversize_allocations.reset_peak();
        st.oversize_segments.reset_peak();
    }

    void reset_accumulated(int index) {
        std::lock_guard<std::mutex> lock(mutex_);
        MemoryStats& st = pools_.at(index).stats;
        reset_accumulated(st.all);
        reset_accumulated(st.small_pool);
        reset_accumulated(st.large_pool);
        st.oversize_allocations.reset_accumulated();
        st.oversize_segments.reset_accumulated();
        st.num_alloc_retries = 0;
        st.num_ooms = 0;
    }

    void empty_cache() {
        std::lock_guard<std::mutex> lock(mutex_);
        for (int index = 0; index < device_count(); ++index) release_cached(index);
    }

private:
    static void reset_peak(PoolStats& pool) {
        pool.allocation.reset_peak();
        pool.segment.reset_peak();
        pool.active.reset_peak();
        pool.inactive_split.reset_peak();
        pool.allocated_bytes.reset_peak();
        pool.reserved_bytes.reset_peak();
        pool.active_bytes.reset_peak();
        pool.inactive_split_bytes.reset_peak();
        pool.requested_bytes.reset_peak();
    }

    static void reset_accumulated(PoolStats& pool) {
        pool.allocation.reset_accumulated();
        pool.segment.reset_accumulated();
        pool.active.reset_accumulated();
        pool.inactive_split.reset_accumulated();
        pool.allocated_bytes.reset_accumulated();
        pool.reserved_bytes.reset_accumulated();
        pool.active_bytes.reset_accumulated();
        pool.inactive_split_bytes.reset_accumulated();
        pool.requested_bytes.reset_accumulated();
    }

    static char* block_ptr(const Handle& handle) {
        Segment* seg = static_cast<Segment*>(handle.segment);
        return seg->base + handle.offset;
    }

    static void release(void* ctx) {
        if (ctx == nullptr) return;
        Handle* handle = static_cast<Handle*>(ctx);
        CachingAllocator::instance().give_back(handle);
    }

    // ``size`` is the rounded request; ``requested`` is what the caller asked
    // for.  The new block's handle is returned.
    Handle* take(int index, size_t size, size_t requested, aclrtStream s) const {
        std::lock_guard<std::mutex> lock(mutex_);
        DevicePool& pool = pools_.at(index);
        const bool small = is_small_request(size);

        if (Segment* seg = find_free(pool, s, small, size)) {
            size_t offset = 0;
            reserve(pool, size, requested, *seg, offset);
            return make_handle(index, requested, *seg, offset);
        }

        void* ptr = nullptr;
        const size_t seg_size = segment_size(size);
        {
            DeviceGuard guard(index);
            if (aclrtMalloc(&ptr, seg_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                pool.stats.num_alloc_retries += 1;
                release_cached(index);
                ptr = nullptr;
                const aclError retry = aclrtMalloc(&ptr, seg_size, ACL_MEM_MALLOC_HUGE_FIRST);
                if (retry != ACL_SUCCESS) {
                    pool.stats.num_ooms += 1;
                    TP_ACL_CHECK(retry);
                }
            }
        }

        auto owned = std::make_unique<Segment>();
        Segment& seg = *owned;
        seg.base = static_cast<char*>(ptr);
        seg.size = seg_size;
        seg.device = index;
        seg.stream = s;
        seg.small = small;
        seg.blocks.emplace(0, Block{seg_size, true, 0});
        bump(pool.stats, small, &PoolStats::segment, 1);
        bump(pool.stats, small, &PoolStats::reserved_bytes,
             static_cast<int64_t>(seg_size));

        size_t offset = 0;
        reserve(pool, size, requested, seg, offset);
        pool.segments.push_back(std::move(owned));
        return make_handle(index, requested, seg, offset);
    }

    // Best-fit free block of the segment set ``(device, stream, pool)`` large
    // enough for ``size``; null when none is.
    static Segment* find_free(DevicePool& pool, aclrtStream s, bool small, size_t size) {
        Segment* best = nullptr;
        size_t best_size = 0;
        for (auto& owned : pool.segments) {
            Segment& seg = *owned;
            if (seg.stream != s || seg.small != small) continue;
            for (auto& [offset, block] : seg.blocks) {
                if (!block.free || block.size < size) continue;
                if (best == nullptr || block.size < best_size) {
                    best = &seg;
                    best_size = block.size;
                }
            }
        }
        return best;
    }

    // Turn the free block at ``offset`` into a live block of ``size`` bytes,
    // splitting off the remainder when it is worth keeping.
    static void reserve(DevicePool& pool, size_t size, size_t requested, Segment& seg,
                        size_t& offset) {
        auto it = seg.blocks.begin();
        size_t best_size = SIZE_MAX;
        for (auto candidate = seg.blocks.begin(); candidate != seg.blocks.end(); ++candidate) {
            const Block& block = candidate->second;
            if (!block.free || block.size < size) continue;
            if (block.size < best_size) {
                best_size = block.size;
                it = candidate;
            }
        }
        offset = it->first;
        Block& block = it->second;
        const size_t remaining = block.size - size;
        const bool split = seg.small ? remaining >= kMinBlockSize
                                     : remaining > kSmallSize;
        if (split) {
            block.size = size;
            seg.blocks.emplace(offset + size, Block{remaining, true, 0});
        }
        block.free = false;
        block.requested = requested;
        bump(pool.stats, seg.small, &PoolStats::allocation, 1);
        bump(pool.stats, seg.small, &PoolStats::active, 1);
        bump(pool.stats, seg.small, &PoolStats::allocated_bytes,
             static_cast<int64_t>(block.size));
        bump(pool.stats, seg.small, &PoolStats::active_bytes,
             static_cast<int64_t>(block.size));
        bump(pool.stats, seg.small, &PoolStats::requested_bytes,
             static_cast<int64_t>(requested));
        refresh_segment(pool, seg);
    }

    void give_back(Handle* handle) {
        const int index = handle->device;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            DevicePool& pool = pools_.at(index);
            Segment* seg = static_cast<Segment*>(handle->segment);
            Block& block = seg->blocks.at(handle->offset);
            bump(pool.stats, seg->small, &PoolStats::allocation, -1);
            bump(pool.stats, seg->small, &PoolStats::active, -1);
            bump(pool.stats, seg->small, &PoolStats::allocated_bytes,
                 -static_cast<int64_t>(block.size));
            bump(pool.stats, seg->small, &PoolStats::active_bytes,
                 -static_cast<int64_t>(block.size));
            bump(pool.stats, seg->small, &PoolStats::requested_bytes,
                 -static_cast<int64_t>(block.requested));
            block.free = true;
            block.requested = 0;
            merge_free(*seg, handle->offset);
            refresh_segment(pool, *seg);
        }
        prof::mem_record_free(block_ptr(*handle), static_cast<int64_t>(handle->requested),
                              /*cuda=*/true, index, /*stream=*/-1);
        delete handle;
    }

    // Coalesce the free block at ``offset`` with a free neighbour.
    static void merge_free(Segment& seg, size_t offset) {
        auto it = seg.blocks.find(offset);
        auto next = std::next(it);
        if (next != seg.blocks.end() && next->first == offset + it->second.size &&
            next->second.free) {
            it->second.size += next->second.size;
            seg.blocks.erase(next);
        }
        if (it != seg.blocks.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second.size == it->first && prev->second.free) {
                prev->second.size += it->second.size;
                seg.blocks.erase(it);
            }
        }
    }

    // Bring a segment's contribution to its pool's counters up to date after
    // its blocks changed.
    static void refresh_segment(DevicePool& pool, Segment& seg) {
        const bool pristine = seg.blocks.size() == 1 &&
                              seg.blocks.begin()->second.free &&
                              seg.blocks.begin()->second.size == seg.size;
        int64_t count = 0;
        int64_t bytes = 0;
        if (!pristine) {
            for (const auto& [offset, block] : seg.blocks) {
                (void)offset;
                if (block.free) {
                    count += 1;
                    bytes += static_cast<int64_t>(block.size);
                }
            }
        }
        const int64_t delta_count = count - seg.reported_inactive;
        const int64_t delta_bytes = bytes - seg.reported_inactive_bytes;
        if (delta_count != 0) {
            bump(pool.stats, seg.small, &PoolStats::inactive_split, delta_count);
        }
        if (delta_bytes != 0) {
            bump(pool.stats, seg.small, &PoolStats::inactive_split_bytes, delta_bytes);
        }
        seg.reported_inactive = count;
        seg.reported_inactive_bytes = bytes;
    }

    static Handle* make_handle(int index, size_t requested, Segment& seg, size_t offset) {
        Handle* handle = new Handle{index, requested, &seg, offset};
        return handle;
    }

    // Caller holds mutex_.  Waits for the device so no queued kernel still
    // touches a block that goes back to the driver.
    void release_cached(int index) const {
        DevicePool& pool = pools_.at(index);
        bool any = false;
        for (auto& owned : pool.segments) {
            if (is_whole_free(*owned)) { any = true; break; }
        }
        if (!any) return;
        synchronize(index);
        auto it = pool.segments.begin();
        while (it != pool.segments.end()) {
            Segment& seg = **it;
            if (!is_whole_free(seg)) { ++it; continue; }
            refresh_segment(pool, seg);
            bump(pool.stats, seg.small, &PoolStats::segment, -1);
            bump(pool.stats, seg.small, &PoolStats::reserved_bytes,
                 -static_cast<int64_t>(seg.size));
            aclrtFree(seg.base);
            it = pool.segments.erase(it);
        }
    }

    static bool is_whole_free(const Segment& seg) {
        if (seg.blocks.size() != 1) return false;
        const Block& block = seg.blocks.begin()->second;
        return block.free && block.size == seg.size;
    }

public:
    static CachingAllocator& instance() {
        // Never destroyed: tensors released during interpreter teardown
        // still return their blocks here.
        static auto* allocator = new CachingAllocator();
        return *allocator;
    }

private:
    mutable std::mutex mutex_;
    mutable std::array<DevicePool, kMaxDevices> pools_;
};

static ::tensorplay::detail::AllocatorRegisterer g_register_allocator(
    DeviceType::PrivateUse1, &CachingAllocator::instance());

} // namespace

Allocator* allocator() { return &CachingAllocator::instance(); }

MemoryStats memory_stats(int index) { return CachingAllocator::instance().stats(index); }

void reset_peak_memory_stats(int index) { CachingAllocator::instance().reset_peak(index); }

void reset_accumulated_memory_stats(int index) {
    CachingAllocator::instance().reset_accumulated(index);
}

void empty_cache() { CachingAllocator::instance().empty_cache(); }

void write_memory_stats(int index, int64_t* out) {
    const MemoryStats stats = memory_stats(index);
    int64_t* cursor = out;
    const auto put = [&cursor](const Stat& stat) {
        *cursor++ = stat.current;
        *cursor++ = stat.peak;
        *cursor++ = stat.accumulated;
        *cursor++ = stat.freed;
    };
    const std::array<PoolStats MemoryStats::*, 3> pools = {
        &MemoryStats::all, &MemoryStats::small_pool, &MemoryStats::large_pool};
    for (int family = 0; family < 9; ++family) {
        const Stat PoolStats::*member = nullptr;
        switch (family) {
            case 0: member = &PoolStats::allocation; break;
            case 1: member = &PoolStats::segment; break;
            case 2: member = &PoolStats::active; break;
            case 3: member = &PoolStats::inactive_split; break;
            case 4: member = &PoolStats::allocated_bytes; break;
            case 5: member = &PoolStats::reserved_bytes; break;
            case 6: member = &PoolStats::active_bytes; break;
            case 7: member = &PoolStats::inactive_split_bytes; break;
            default: member = &PoolStats::requested_bytes; break;
        }
        for (const auto pool_member : pools) {
            put((stats.*pool_member).*member);
        }
    }
    *cursor++ = stats.num_alloc_retries;
    *cursor++ = stats.num_ooms;
    *cursor++ = stats.max_split_size;
    put(stats.oversize_allocations);
    put(stats.oversize_segments);
}

} // namespace npu
} // namespace tensorplay