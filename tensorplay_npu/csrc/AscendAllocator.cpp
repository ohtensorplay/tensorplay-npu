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
#include <set>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "Allocator.h"
#include "AscendAllocator.h"
#include "AscendOpApi.h"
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
    aclrtStream stream;              // the stream the block was taken on
    std::vector<aclrtStream> uses;   // other streams that touched the bytes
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

// A block that was freed while another stream still had work on it: the
// events below are recorded on those streams, and the block returns to its
// stream's free list only once they have all completed.
struct Pending {
    Handle* handle;
    std::vector<uint64_t> events;
};

struct DevicePool {
    std::vector<std::unique_ptr<Segment>> segments;
    std::vector<Pending> pending;
    MemoryStats stats;
    // Best-fit index over the free blocks of every segment, one multimap per
    // (stream, pool class) because a block is only reusable on its own stream.
    // Without it each request walked every segment and block, which is what
    // made a cached allocation cost several microseconds as soon as a workload
    // had split a few hundred segments.
    // Keyed by (block size, offset, segment) so the entry is unique: an erase
    // is then a lookup rather than a walk over every block of that size, which
    // matters once a workload holds hundreds of same-sized pieces.
    using FreeEntries = std::set<std::tuple<size_t, size_t, Segment*>>;
    std::map<std::pair<aclrtStream, bool>, FreeEntries> free;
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
        for (int index = 0; index < device_count(); ++index) {
            synchronize(index);
            drain(pools_.at(index));
            release_cached(index);
        }
    }

    void record(int index, void* base, aclrtStream s) {
        // A launch queued on the worker has not reached its stream yet; record
        // the other stream's event only after it has, or the event would order
        // the free ahead of work that still reads the block.
        detail::TaskQueue::get().wait(index);
        record_locked(index, base, s);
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
        drain(pool);

        std::pair<Segment*, size_t> slot = find_free(pool, s, small, size);
        if (slot.first != nullptr) {
            reserve(pool, size, requested, *slot.first, slot.second);
            Handle* handle = make_handle(index, requested, *slot.first, slot.second);
            live_[block_ptr(*handle)] = handle;
            return handle;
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

        reserve(pool, size, requested, seg, 0);
        pool.segments.push_back(std::move(owned));
        Handle* handle = make_handle(index, requested, seg, 0);
        live_[block_ptr(*handle)] = handle;
        return handle;
    }

    static void index_add(DevicePool& pool, Segment& seg, size_t offset, size_t size) {
        pool.free[{seg.stream, seg.small}].emplace(size, offset, &seg);
    }

    static void index_erase(DevicePool& pool, Segment& seg, size_t offset, size_t size) {
        auto kit = pool.free.find({seg.stream, seg.small});
        if (kit == pool.free.end()) return;
        kit->second.erase(std::make_tuple(size, offset, &seg));
    }

    // Smallest free block of the ``(stream, pool class)`` set that fits
    // ``size``; {nullptr, 0} when none is.
    static std::pair<Segment*, size_t> find_free(DevicePool& pool, aclrtStream s, bool small,
                                                 size_t size) {
        auto kit = pool.free.find({s, small});
        if (kit == pool.free.end()) return {nullptr, 0};
        auto it = kit->second.lower_bound(std::make_tuple(size, size_t(0), nullptr));
        if (it == kit->second.end()) return {nullptr, 0};
        return {std::get<2>(*it), std::get<1>(*it)};
    }

    // Turn the free block at ``offset`` into a live block of ``size`` bytes,
    // splitting off the remainder when it is worth keeping.
    static void reserve(DevicePool& pool, size_t size, size_t requested, Segment& seg,
                        size_t offset) {
        auto it = seg.blocks.find(offset);
        Block& block = it->second;
        const size_t remaining = block.size - size;
        const bool split = seg.small ? remaining >= kMinBlockSize
                                     : remaining > kSmallSize;
        index_erase(pool, seg, offset, block.size);
        if (split) {
            block.size = size;
            seg.blocks.emplace(offset + size, Block{remaining, true, 0});
            index_add(pool, seg, offset + size, remaining);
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
        void* data = block_ptr(*handle);
        const size_t requested = handle->requested;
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
                 -static_cast<int64_t>(requested));
            live_.erase(data);

            if (handle->uses.empty()) {
                finish_free(pool, handle);
                delete handle;
            } else {
                // Another stream's work may still read the block.  Order its
                // free behind that work and hand the block back when the
                // recorded events complete.
                Pending pending;
                pending.handle = handle;
                for (aclrtStream used : handle->uses) {
                    const uint64_t event = event_create();
                    if (event == 0) {
                        // No event: drain that stream before reusing the block.
                        stream_synchronize(index, used);
                        continue;
                    }
                    event_record_on_stream(event, index, used);
                    pending.events.push_back(event);
                }
                handle->uses.clear();
                if (pending.events.empty()) {
                    finish_free(pool, handle);
                    delete handle;
                } else {
                    pool.pending.push_back(std::move(pending));
                }
            }
        }
        prof::mem_record_free(data, static_cast<int64_t>(requested),
                              /*cuda=*/true, index, /*stream=*/-1);
    }

    // Mark a live allocation as used by ``s``.  Blocks taken on a stream stay
    // in that stream's free list, so another stream is recorded here and the
    // free is deferred until it drains.
    void record_locked(int index, void* base, aclrtStream s) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = live_.find(base);
        if (it == live_.end()) return;
        Handle* handle = it->second;
        if (s == handle->stream) return;
        const auto& uses = handle->uses;
        if (std::find(uses.begin(), uses.end(), s) == uses.end()) {
            handle->uses.push_back(s);
        }
    }

    // Return a block whose streams have drained to its pool.
    static void finish_free(DevicePool& pool, Handle* handle) {
        Segment* seg = static_cast<Segment*>(handle->segment);
        Block& block = seg->blocks.at(handle->offset);
        block.free = true;
        block.requested = 0;
        merge_free(pool, *seg, handle->offset);
        refresh_segment(pool, *seg);
    }

    // Recycle blocks whose recorded work has completed.
    static void drain(DevicePool& pool) {
        auto it = pool.pending.begin();
        while (it != pool.pending.end()) {
            bool ready = true;
            for (uint64_t event : it->events) {
                if (!event_query(event)) {
                    ready = false;
                    break;
                }
            }
            if (!ready) {
                ++it;
                continue;
            }
            for (uint64_t event : it->events) event_destroy(event);
            finish_free(pool, it->handle);
            delete it->handle;
            it = pool.pending.erase(it);
        }
    }

    // Coalesce the free block at ``offset`` with a free neighbour, moving the
    // merged block's index entry with it.
    static void merge_free(DevicePool& pool, Segment& seg, size_t offset) {
        auto it = seg.blocks.find(offset);
        auto next = std::next(it);
        if (next != seg.blocks.end() && next->first == offset + it->second.size &&
            next->second.free) {
            index_erase(pool, seg, next->first, next->second.size);
            it->second.size += next->second.size;
            seg.blocks.erase(next);
        }
        if (it != seg.blocks.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second.size == it->first && prev->second.free) {
                index_erase(pool, seg, prev->first, prev->second.size);
                prev->second.size += it->second.size;
                seg.blocks.erase(it);
                index_add(pool, seg, prev->first, prev->second.size);
                return;
            }
        }
        index_add(pool, seg, it->first, it->second.size);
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
        rebuild_index(pool);
    }

    // Rebuild the best-fit index from the segments that remain.
    static void rebuild_index(DevicePool& pool) {
        pool.free.clear();
        for (auto& owned : pool.segments) {
            for (auto& [offset, block] : owned->blocks) {
                if (block.free) index_add(pool, *owned, offset, block.size);
            }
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
    mutable std::unordered_map<void*, Handle*> live_;  // allocation base -> handle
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

void record_stream(int index, void* base) {
    if (base == nullptr) return;
    CachingAllocator::instance().record(index, base, current_stream(index));
}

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