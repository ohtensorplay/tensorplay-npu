// Next-gen caching allocator for Ascend device memory:
// - Fast size-class exact bins + best-fit fallback + handle slab pool
// - Optional VMM expandable segments (TP_NPU_ALLOC_CONF=expandable_segments:True)
//   using aclrtReserveMemAddress / aclrtMallocPhysical / aclrtMapMem
// - Graph-private MemPool support for ACLGraph (isolated per-pool segments,
//   refcounted pool retention across replays, capture-safe RelaxedCaptureGuard)
// - Direct raw_alloc / raw_delete for aclnn workspaces and Triton-Ascend

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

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
constexpr size_t kGB = size_t(1) << 30;
// Requests up to this size share a 2 MiB segment.
constexpr size_t kSmallSize = kMB;
constexpr size_t kSmallBuffer = 2 * kMB;
constexpr size_t kMinBlockSize = 512;
// Requests between kSmallSize and kMinLargeAlloc share a 20 MiB segment.
constexpr size_t kMinLargeAlloc = 10 * kMB;
constexpr size_t kLargeSegment = 20 * kMB;
constexpr size_t kRoundLarge = 2 * kMB;

// VMM expandable segment defaults (virtual address space only; physical HBM
// chunks are mapped on demand in <= 64 MiB chunks aligned to 2 MiB granules
// and unmapped on pressure — including interior holes).
constexpr size_t kVmmDefaultGranularity = 2 * kMB;
constexpr size_t kVmmSmallReserveSize = 256 * kMB;
constexpr size_t kVmmLargeReserveSize = 8 * kGB;
constexpr size_t kVmmMaxChunkSize = 64 * kMB;

// Number of fast power-of-2 size-class bins for small requests:
// 512B, 1KB, 2KB, 4KB, 8KB, 16KB, 32KB, 64KB, 128KB, 256KB, 512KB, 1MB -> 12 bins.
constexpr int kNumSmallBins = 12;

struct AllocConfig {
    bool expandable_segments = false;
    size_t max_split_size = SIZE_MAX;
};

std::string to_lower_copy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

const AllocConfig& alloc_config() {
    static const AllocConfig cfg = [] {
        AllocConfig out;
        const char* env = std::getenv("TP_NPU_ALLOC_CONF");
        if (env == nullptr || env[0] == '\0') return out;
        std::string text(env);
        size_t pos = 0;
        while (pos < text.size()) {
            size_t comma = text.find(',', pos);
            if (comma == std::string::npos) comma = text.size();
            std::string item = text.substr(pos, comma - pos);
            pos = comma + 1;
            const size_t colon = item.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = to_lower_copy(item.substr(0, colon));
            const std::string val = to_lower_copy(item.substr(colon + 1));
            if (key == "expandable_segments") {
                out.expandable_segments = (val == "true" || val == "1" || val == "on");
            } else if (key == "max_split_size_mb") {
                const long long mb = std::atoll(val.c_str());
                if (mb > 0) {
                    out.max_split_size = static_cast<size_t>(mb) * kMB;
                }
            }
        }
        return out;
    }();
    return cfg;
}

size_t round_size(size_t nbytes) {
    if (nbytes < kMinBlockSize) return kMinBlockSize;
    return (nbytes + kMinBlockSize - 1) / kMinBlockSize * kMinBlockSize;
}

size_t align_up(size_t value, size_t alignment) {
    if (alignment <= 1) return value;
    return (value + alignment - 1) / alignment * alignment;
}

// Segment a request of ``size`` bytes (already rounded) is taken from.
size_t segment_size(size_t size) {
    if (size <= kSmallSize) return kSmallBuffer;
    if (size < kMinLargeAlloc) return kLargeSegment;
    return (size + kRoundLarge - 1) / kRoundLarge * kRoundLarge;
}

bool is_small_request(size_t size) { return size <= kSmallSize; }

// Exact power-of-2 bin index in [0, kNumSmallBins) or -1 if not a bin size.
inline int exact_bin_of(size_t size) {
    if (size < kMinBlockSize || size > kSmallSize) return -1;
    if ((size & (size - 1)) != 0) return -1;
    return static_cast<int>(__builtin_ctzll(static_cast<unsigned long long>(size))) - 9;
}

// Per-thread active MemPool stack per device.
struct ThreadPoolState {
    std::array<std::vector<MemPoolId>, kMaxDevices> stacks;
    std::array<MemPoolId, kMaxDevices> current{};
};

ThreadPoolState& thread_pool_state() {
    thread_local ThreadPoolState state;
    return state;
}

struct VmmChunk {
    size_t offset = 0;
    size_t size = 0;
    aclrtDrvMemHandle handle = nullptr;
};

struct Handle {
    int device = 0;
    size_t requested = 0;
    void* segment = nullptr;  // Segment*
    size_t offset = 0;
    aclrtStream stream = nullptr;
    MemPoolId pool_id = 0;
    std::vector<aclrtStream> uses;
    std::vector<std::shared_ptr<DeferredReady>> deferred;
};

struct Block {
    size_t size = 0;
    bool free = true;
    size_t requested = 0;
};

struct Segment {
    char* base = nullptr;
    size_t size = 0;  // currently mapped/usable bytes
    int device = 0;
    aclrtStream stream = nullptr;
    MemPoolId pool_id = 0;
    bool small = true;
    // VMM expandable segment state (unused when vmm == false).
    bool vmm = false;
    size_t reserved_va_size = 0;
    size_t vmm_granularity = kVmmDefaultGranularity;
    aclrtMemAttr vmm_mem_attr = ACL_HBM_MEM_HUGE;
    std::vector<VmmChunk> vmm_chunks;

    std::map<size_t, Block> blocks;  // offset -> block
    int64_t reported_inactive = 0;
    int64_t reported_inactive_bytes = 0;
};

struct Pending {
    Handle* handle;
    std::vector<uint64_t> events;
    std::vector<std::shared_ptr<DeferredReady>> deferred;
};

struct PoolKey {
    aclrtStream stream = nullptr;
    MemPoolId pool_id = 0;
    bool small = true;

    bool operator==(const PoolKey& other) const {
        return stream == other.stream && pool_id == other.pool_id && small == other.small;
    }
    bool operator<(const PoolKey& other) const {
        return std::tie(stream, pool_id, small) <
               std::tie(other.stream, other.pool_id, other.small);
    }
};

struct FreeBucket {
    using FreeEntries = std::set<std::tuple<size_t, size_t, Segment*>>;
    FreeEntries all;
    // Fast exact-fit lifo stacks for power-of-2 small blocks (512B..1MB).
    // Entries mirror items in `all` for O(1) pop on exact-size hits.
    std::array<std::vector<std::pair<Segment*, size_t>>, kNumSmallBins> exact_bins;
};

struct DevicePool {
    std::vector<std::unique_ptr<Segment>> segments;
    std::vector<Pending> pending;
    MemoryStats stats;
    std::map<PoolKey, FreeBucket> free;
    std::unordered_map<MemPoolId, int64_t> pool_refcounts;
    bool vmm_probed = false;
    bool vmm_supported = false;
    size_t vmm_granularity = kVmmDefaultGranularity;
    aclrtMemAttr vmm_mem_attr = ACL_HBM_MEM_HUGE;
};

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
    CachingAllocator() {
        const size_t max_split = alloc_config().max_split_size;
        for (auto& pool : pools_) {
            pool.stats.max_split_size =
                max_split == SIZE_MAX ? -1 : static_cast<int64_t>(max_split);
        }
    }

    DataPtr allocate(size_t nbytes) const override {
        return allocate(nbytes, Device(DeviceType::PrivateUse1, current_device()));
    }

    DataPtr allocate(size_t nbytes, const Device& device) const override {
        const int index = index_of(device);
        const Device placed(DeviceType::PrivateUse1, index);
        if (nbytes == 0) return DataPtr(nullptr, nullptr, &release, placed);
        const size_t radix = round_size(nbytes);
        const aclrtStream s = current_stream(index);
        const MemPoolId pool_id = thread_pool_state().current[index];
        Handle* handle = take(index, radix, nbytes, s, pool_id);
        void* ptr = block_ptr(*handle);
        prof::mem_record_alloc(ptr, static_cast<int64_t>(nbytes), /*cuda=*/true, index,
                               reinterpret_cast<int64_t>(s));
        return DataPtr(ptr, handle, &release, placed);
    }

    void* raw_alloc(size_t nbytes, int index) const {
        if (nbytes == 0) return nullptr;
        if (index < 0) index = current_device();
        const size_t radix = round_size(nbytes);
        const aclrtStream s = current_stream(index);
        const MemPoolId pool_id = thread_pool_state().current[index];
        Handle* handle = take(index, radix, nbytes, s, pool_id);
        return block_ptr(*handle);
    }

    void raw_delete(void* ptr) {
        if (ptr == nullptr) return;
        Handle* handle = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = live_.find(ptr);
            if (it == live_.end()) return;
            handle = it->second;
        }
        give_back(handle);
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
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (int index = 0; index < device_count(); ++index) {
                if (is_any_stream_capturing()) continue;
                synchronize(index);
                drain_blocking(pools_.at(index));
                release_cached(index, /*allow_sync=*/false);
            }
        }
#if defined(__GLIBC__)
        // Return stale 4 KiB-fragmented free heap pages to the OS so future
        // large host allocations fault clean 2 MiB THPs for full DMA speed.
        (void)malloc_trim(0);
#endif
    }

    void empty_cache_device(int index) {
        if (index < 0 || index >= device_count()) return;
        std::lock_guard<std::mutex> lock(mutex_);
        if (is_any_stream_capturing()) return;
        synchronize(index);
        drain_blocking(pools_.at(index));
        release_cached(index, /*allow_sync=*/false);
    }

    void record(int index, void* base, aclrtStream s) {
        if (!is_stream_capturing(index, s)) {
            detail::TaskQueue::get().wait(index);
        }
        record_locked(index, base, s);
    }

    void record_deferred(int /*index*/, void* base, std::shared_ptr<DeferredReady> ready) {
        if (base == nullptr || !ready) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = live_.find(base);
        if (it == live_.end()) return;
        it->second->deferred.push_back(std::move(ready));
    }

    void on_stream_destroyed(int index, aclrtStream s) {
        if (s == nullptr) return;
        std::lock_guard<std::mutex> lock(mutex_);
        // Stream has already been synchronized prior to destruction, so any
        // live handles referencing it no longer need deferred event waits.
        for (auto& [ptr, handle] : live_) {
            (void)ptr;
            if (handle->device != index || handle->uses.empty()) continue;
            auto& uses = handle->uses;
            uses.erase(std::remove(uses.begin(), uses.end(), s), uses.end());
        }
        drain(pools_.at(index));
        detail::release_op_workspace_for_stream(index, s);
    }

    void begin_pool(int index, MemPoolId pool_id) {
        TP_CHECK(pool_id != 0, "begin_allocate_to_pool requires a non-zero MemPoolId");
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pools_.at(index).pool_refcounts[pool_id] += 1;
        }
        auto& st = thread_pool_state();
        st.stacks[index].push_back(pool_id);
        st.current[index] = pool_id;
    }

    void end_pool(int index, MemPoolId pool_id) {
        auto& st = thread_pool_state();
        auto& stack = st.stacks[index];
        if (!stack.empty() && stack.back() == pool_id) {
            stack.pop_back();
        } else {
            auto it = std::find(stack.rbegin(), stack.rend(), pool_id);
            if (it != stack.rend()) {
                stack.erase(std::next(it).base());
            }
        }
        st.current[index] = stack.empty() ? 0 : stack.back();
    }

    void release_pool(int index, MemPoolId pool_id) {
        if (pool_id == 0) return;
        std::lock_guard<std::mutex> lock(mutex_);
        DevicePool& pool = pools_.at(index);
        auto it = pool.pool_refcounts.find(pool_id);
        if (it == pool.pool_refcounts.end()) return;
        it->second -= 1;
        if (it->second <= 0) {
            pool.pool_refcounts.erase(it);
            // Reclaim any wholly-free segments from this retired private pool.
            drain(pool);
            release_pool_segments_locked(index, pool_id);
        }
    }

    int64_t pool_use_count(int index, MemPoolId pool_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto& refs = pools_.at(index).pool_refcounts;
        auto it = refs.find(pool_id);
        return it == refs.end() ? 0 : it->second;
    }

    bool is_expandable_enabled() const { return alloc_config().expandable_segments; }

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

    Handle* alloc_handle(int index, size_t requested, Segment& seg, size_t offset,
                         aclrtStream s, MemPoolId pool_id) const {
        Handle* h = nullptr;
        if (!free_handles_.empty()) {
            h = free_handles_.back();
            free_handles_.pop_back();
            h->uses.clear();
            h->deferred.clear();
        } else {
            h = new Handle();
        }
        h->device = index;
        h->requested = requested;
        h->segment = &seg;
        h->offset = offset;
        h->stream = s;
        h->pool_id = pool_id;
        return h;
    }

    void recycle_handle(Handle* h) const {
        h->uses.clear();
        h->deferred.clear();
        if (free_handles_.size() < 4096) {
            free_handles_.push_back(h);
        } else {
            delete h;
        }
    }

    static void probe_vmm(DevicePool& pool, int index) {
        if (pool.vmm_probed) return;
        pool.vmm_probed = true;
        if (!alloc_config().expandable_segments) {
            pool.vmm_supported = false;
            return;
        }
        ForceDeviceGuard guard(index);
        RelaxedCaptureGuard cap_guard;
        for (aclrtMemAttr attr : {ACL_HBM_MEM_HUGE, ACL_HBM_MEM_NORMAL, ACL_MEM_HUGE}) {
            aclrtPhysicalMemProp prop{};
            prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
            prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
            prop.memAttr = attr;
            prop.location.id = static_cast<uint32_t>(index);
            prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
            prop.reserve = 0;
            size_t gran = 0;
            if (aclrtMemGetAllocationGranularity(
                    &prop, ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED, &gran) == ACL_SUCCESS &&
                gran > 0) {
                // Verify one tiny reserve/release succeeds on this driver.
                void* test_va = nullptr;
                if (aclrtReserveMemAddress(&test_va, gran, 0, nullptr, 0) == ACL_SUCCESS &&
                    test_va != nullptr) {
                    (void)aclrtReleaseMemAddress(test_va);
                    pool.vmm_supported = true;
                    pool.vmm_granularity = gran;
                    pool.vmm_mem_attr = attr;
                    return;
                }
            }
        }
        pool.vmm_supported = false;
    }

    // Map [base + offset, base + offset + total_bytes) in chunks <= kVmmMaxChunkSize
    // so interior free regions can later be unmapped without pinning huge extents.
    static bool map_vmm_range(int index, aclrtMemAttr mem_attr, char* base, size_t offset,
                              size_t total_bytes, size_t gran,
                              std::vector<VmmChunk>& out_chunks) {
        const size_t max_chunk = align_up(kVmmMaxChunkSize, gran);
        const size_t start_count = out_chunks.size();
        aclrtPhysicalMemProp prop{};
        prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
        prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
        prop.memAttr = mem_attr;
        prop.location.id = static_cast<uint32_t>(index);
        prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        prop.reserve = 0;

        size_t pos = offset;
        size_t remaining = total_bytes;
        while (remaining > 0) {
            const size_t chunk_bytes = std::min(remaining, max_chunk);
            aclrtDrvMemHandle handle = nullptr;
            if (aclrtMallocPhysical(&handle, chunk_bytes, &prop, 0) != ACL_SUCCESS) {
                for (size_t i = start_count; i < out_chunks.size(); ++i) {
                    (void)aclrtUnmapMem(base + out_chunks[i].offset);
                    (void)aclrtFreePhysical(out_chunks[i].handle);
                }
                out_chunks.resize(start_count);
                return false;
            }
            if (aclrtMapMem(base + pos, chunk_bytes, 0, handle, 0) != ACL_SUCCESS) {
                (void)aclrtFreePhysical(handle);
                for (size_t i = start_count; i < out_chunks.size(); ++i) {
                    (void)aclrtUnmapMem(base + out_chunks[i].offset);
                    (void)aclrtFreePhysical(out_chunks[i].handle);
                }
                out_chunks.resize(start_count);
                return false;
            }
            out_chunks.push_back(VmmChunk{pos, chunk_bytes, handle});
            pos += chunk_bytes;
            remaining -= chunk_bytes;
        }
        return true;
    }

    // Remap an unmapped interior VMM hole run (optionally merged with adjacent
    // free mapped blocks) to satisfy `needed` without growing tail VA.
    static bool try_remap_vmm_hole_in_segment(DevicePool& pool, Segment& seg, int index,
                                              size_t needed, Segment** out_seg,
                                              size_t* out_offset, bool* oom_hit) {
        const size_t n = seg.vmm_chunks.size();
        size_t i = 0;
        while (i < n) {
            if (seg.vmm_chunks[i].handle != nullptr) {
                ++i;
                continue;
            }
            size_t j = i;
            size_t hole_bytes = 0;
            while (j < n && seg.vmm_chunks[j].handle == nullptr) {
                hole_bytes += seg.vmm_chunks[j].size;
                ++j;
            }
            const size_t run_end = j - 1;  // inclusive
            const size_t hole_start = seg.vmm_chunks[i].offset;
            const size_t hole_end = seg.vmm_chunks[run_end].offset + seg.vmm_chunks[run_end].size;

            size_t left_free = 0;
            size_t left_start = hole_start;
            auto lit = seg.blocks.lower_bound(hole_start);
            if (lit != seg.blocks.begin()) {
                auto prev = std::prev(lit);
                if (prev->second.free && prev->first + prev->second.size == hole_start) {
                    left_free = prev->second.size;
                    left_start = prev->first;
                }
            }

            size_t right_free = 0;
            auto rit = seg.blocks.find(hole_end);
            if (rit != seg.blocks.end() && rit->second.free) {
                right_free = rit->second.size;
            }

            if (left_free + hole_bytes + right_free < needed) {
                i = j;
                continue;
            }

            size_t k = i;
            size_t accum = left_free;
            while (k <= run_end) {
                accum += seg.vmm_chunks[k].size;
                const size_t avail = accum + (k == run_end ? right_free : 0);
                if (avail >= needed) break;
                ++k;
            }
            if (k > run_end) k = run_end;

            aclrtPhysicalMemProp prop{};
            prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
            prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
            prop.memAttr = seg.vmm_mem_attr;
            prop.location.id = static_cast<uint32_t>(index);
            prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
            prop.reserve = 0;

            size_t mapped_end = i;
            for (size_t m = i; m <= k; ++m) {
                aclrtDrvMemHandle h = nullptr;
                if (aclrtMallocPhysical(&h, seg.vmm_chunks[m].size, &prop, 0) != ACL_SUCCESS) {
                    *oom_hit = true;
                    break;
                }
                if (aclrtMapMem(seg.base + seg.vmm_chunks[m].offset, seg.vmm_chunks[m].size, 0, h,
                                0) != ACL_SUCCESS) {
                    (void)aclrtFreePhysical(h);
                    *oom_hit = true;
                    break;
                }
                seg.vmm_chunks[m].handle = h;
                mapped_end = m + 1;
            }
            if (mapped_end <= k) {
                for (size_t m = i; m < mapped_end; ++m) {
                    (void)aclrtUnmapMem(seg.base + seg.vmm_chunks[m].offset);
                    (void)aclrtFreePhysical(seg.vmm_chunks[m].handle);
                    seg.vmm_chunks[m].handle = nullptr;
                }
                return false;
            }

            const size_t remap_offset = seg.vmm_chunks[i].offset;
            const size_t remap_bytes =
                (seg.vmm_chunks[k].offset + seg.vmm_chunks[k].size) - remap_offset;
            bump(pool.stats, seg.small, &PoolStats::reserved_bytes,
                 static_cast<int64_t>(remap_bytes));
            seg.blocks.emplace(remap_offset, Block{remap_bytes, true, 0});
            merge_free(pool, seg, remap_offset);
            refresh_segment(pool, seg);
            *out_seg = &seg;
            *out_offset = left_start;
            return true;
        }
        return false;
    }

    static bool try_expand_vmm_segment_once(DevicePool& pool, int index, aclrtStream s,
                                            MemPoolId pool_id, bool small, size_t needed,
                                            Segment** out_seg, size_t* out_offset,
                                            bool* oom_hit) {
        if (!pool.vmm_supported) return false;
        ForceDeviceGuard guard(index);
        RelaxedCaptureGuard cap_guard;

        // Pass 1: reuse unmapped interior VMM holes before growing tail VA.
        for (auto& owned : pool.segments) {
            Segment& seg = *owned;
            if (!seg.vmm || seg.stream != s || seg.pool_id != pool_id || seg.small != small) {
                continue;
            }
            if (try_remap_vmm_hole_in_segment(pool, seg, index, needed, out_seg, out_offset,
                                              oom_hit)) {
                return true;
            }
            if (*oom_hit) return false;
        }

        // Pass 2: expand an existing VMM segment at its tail.
        for (auto& owned : pool.segments) {
            Segment& seg = *owned;
            if (!seg.vmm || seg.stream != s || seg.pool_id != pool_id || seg.small != small) {
                continue;
            }
            size_t tail_free = 0;
            size_t tail_offset = seg.size;
            if (!seg.blocks.empty()) {
                auto last = std::prev(seg.blocks.end());
                if (last->second.free && last->first + last->second.size == seg.size) {
                    tail_free = last->second.size;
                    tail_offset = last->first;
                }
            }
            if (tail_free >= needed) {
                *out_seg = &seg;
                *out_offset = tail_offset;
                return true;
            }
            const size_t deficit = needed - tail_free;
            const size_t expand = align_up(
                std::max(deficit, seg.small ? kSmallBuffer : seg.vmm_granularity),
                seg.vmm_granularity);
            if (seg.size + expand > seg.reserved_va_size) continue;

            const size_t old_size = seg.size;
            if (!map_vmm_range(index, seg.vmm_mem_attr, seg.base, old_size, expand,
                               seg.vmm_granularity, seg.vmm_chunks)) {
                *oom_hit = true;
                return false;
            }
            seg.size += expand;
            bump(pool.stats, seg.small, &PoolStats::reserved_bytes,
                 static_cast<int64_t>(expand));

            if (tail_free > 0) {
                auto last = std::prev(seg.blocks.end());
                index_erase(pool, seg, last->first, last->second.size);
                last->second.size += expand;
                index_add(pool, seg, last->first, last->second.size);
                *out_seg = &seg;
                *out_offset = last->first;
            } else {
                seg.blocks.emplace(old_size, Block{expand, true, 0});
                index_add(pool, seg, old_size, expand);
                *out_seg = &seg;
                *out_offset = old_size;
            }
            refresh_segment(pool, seg);
            return true;
        }
        return false;
    }

    // Attempt to remap an interior VMM hole or expand an existing VMM segment
    // in-place for (s, pool_id, small), with OOM cache reclamation + retry.
    bool try_expand_vmm_segment(DevicePool& pool, int index, aclrtStream s,
                                MemPoolId pool_id, bool small, size_t needed,
                                Segment** out_seg, size_t* out_offset) const {
        bool oom_hit = false;
        if (try_expand_vmm_segment_once(pool, index, s, pool_id, small, needed, out_seg,
                                        out_offset, &oom_hit)) {
            return true;
        }
        if (oom_hit && !is_stream_capturing(index, s)) {
            pool.stats.num_alloc_retries += 1;
            release_cached(index, /*allow_sync=*/true);
            // Releasing pending cross-stream frees may have satisfied `needed` directly.
            std::pair<Segment*, size_t> slot = find_free(pool, s, pool_id, small, needed);
            if (slot.first != nullptr) {
                *out_seg = slot.first;
                *out_offset = slot.second;
                return true;
            }
            bool retry_oom = false;
            return try_expand_vmm_segment_once(pool, index, s, pool_id, small, needed, out_seg,
                                               out_offset, &retry_oom);
        }
        return false;
    }

    static std::unique_ptr<Segment> create_vmm_segment(DevicePool& pool, int index,
                                                       aclrtStream s, MemPoolId pool_id,
                                                       bool small, size_t initial_size) {
        if (!pool.vmm_supported) return nullptr;
        const size_t gran = pool.vmm_granularity;
        const size_t mapped = align_up(initial_size, gran);
        const size_t reserve = align_up(
            std::max(mapped, small ? kVmmSmallReserveSize : kVmmLargeReserveSize), gran);

        ForceDeviceGuard guard(index);
        RelaxedCaptureGuard cap_guard;

        void* va = nullptr;
        if (aclrtReserveMemAddress(&va, reserve, 0, nullptr, 0) != ACL_SUCCESS || va == nullptr) {
            return nullptr;
        }

        std::vector<VmmChunk> chunks;
        if (!map_vmm_range(index, pool.vmm_mem_attr, static_cast<char*>(va), 0, mapped, gran,
                           chunks)) {
            (void)aclrtReleaseMemAddress(va);
            return nullptr;
        }

        auto owned = std::make_unique<Segment>();
        owned->base = static_cast<char*>(va);
        owned->size = mapped;
        owned->device = index;
        owned->stream = s;
        owned->pool_id = pool_id;
        owned->small = small;
        owned->vmm = true;
        owned->reserved_va_size = reserve;
        owned->vmm_granularity = gran;
        owned->vmm_mem_attr = pool.vmm_mem_attr;
        owned->vmm_chunks = std::move(chunks);
        owned->blocks.emplace(0, Block{mapped, true, 0});
        return owned;
    }

    static size_t mapped_bytes(const Segment& seg) {
        if (!seg.vmm) return seg.size;
        size_t total = 0;
        for (const VmmChunk& chunk : seg.vmm_chunks) {
            if (chunk.handle != nullptr) total += chunk.size;
        }
        return total;
    }

    static void free_segment_backing(Segment& seg) {
        ForceDeviceGuard guard(seg.device);
        if (seg.vmm) {
            for (const VmmChunk& chunk : seg.vmm_chunks) {
                if (chunk.handle != nullptr) {
                    (void)aclrtUnmapMem(seg.base + chunk.offset);
                    (void)aclrtFreePhysical(chunk.handle);
                }
            }
            seg.vmm_chunks.clear();
            if (seg.base != nullptr) {
                (void)aclrtReleaseMemAddress(seg.base);
            }
        } else if (seg.base != nullptr) {
            (void)aclrtFree(seg.base);
        }
        seg.base = nullptr;
    }

    Handle* take(int index, size_t size, size_t requested, aclrtStream s,
                 MemPoolId pool_id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        DevicePool& pool = pools_.at(index);
        const bool small = is_small_request(size);
        drain(pool);

        std::pair<Segment*, size_t> slot = find_free(pool, s, pool_id, small, size);
        if (slot.first != nullptr) {
            reserve(pool, size, requested, *slot.first, slot.second);
            Handle* handle = alloc_handle(index, requested, *slot.first, slot.second, s, pool_id);
            live_[block_ptr(*handle)] = handle;
            return handle;
        }

        probe_vmm(pool, index);

        // Try expanding an existing VMM segment in-place before allocating a new segment.
        Segment* expanded_seg = nullptr;
        size_t expanded_offset = 0;
        if (try_expand_vmm_segment(pool, index, s, pool_id, small, size, &expanded_seg,
                                   &expanded_offset)) {
            reserve(pool, size, requested, *expanded_seg, expanded_offset);
            Handle* handle =
                alloc_handle(index, requested, *expanded_seg, expanded_offset, s, pool_id);
            live_[block_ptr(*handle)] = handle;
            return handle;
        }

        const size_t seg_size = segment_size(size);
        std::unique_ptr<Segment> owned;

        if (pool.vmm_supported) {
            owned = create_vmm_segment(pool, index, s, pool_id, small, seg_size);
            if (!owned && !is_stream_capturing(index, s)) {
                pool.stats.num_alloc_retries += 1;
                release_cached(index, /*allow_sync=*/true);
                owned = create_vmm_segment(pool, index, s, pool_id, small, seg_size);
            }
        }

        if (!owned) {
            void* ptr = nullptr;
            {
                DeviceGuard guard(index);
                RelaxedCaptureGuard cap_guard;
                if (aclrtMalloc(&ptr, seg_size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                    if (!is_stream_capturing(index, s)) {
                        pool.stats.num_alloc_retries += 1;
                        release_cached(index, /*allow_sync=*/true);
                    }
                    ptr = nullptr;
                    const aclError retry = aclrtMalloc(&ptr, seg_size, ACL_MEM_MALLOC_HUGE_FIRST);
                    if (retry != ACL_SUCCESS) {
                        pool.stats.num_ooms += 1;
                        TP_ACL_CHECK(retry);
                    }
                }
            }
            owned = std::make_unique<Segment>();
            owned->base = static_cast<char*>(ptr);
            owned->size = seg_size;
            owned->device = index;
            owned->stream = s;
            owned->pool_id = pool_id;
            owned->small = small;
            owned->blocks.emplace(0, Block{seg_size, true, 0});
        }

        Segment& seg = *owned;
        bump(pool.stats, small, &PoolStats::segment, 1);
        bump(pool.stats, small, &PoolStats::reserved_bytes,
             static_cast<int64_t>(seg.size));
        index_add(pool, seg, 0, seg.size);

        reserve(pool, size, requested, seg, 0);
        pool.segments.push_back(std::move(owned));
        Handle* handle = alloc_handle(index, requested, seg, 0, s, pool_id);
        live_[block_ptr(*handle)] = handle;
        return handle;
    }

    static void index_add(DevicePool& pool, Segment& seg, size_t offset, size_t size) {
        FreeBucket& bucket = pool.free[PoolKey{seg.stream, seg.pool_id, seg.small}];
        bucket.all.emplace(size, offset, &seg);
        if (seg.small) {
            const int bin = exact_bin_of(size);
            if (bin >= 0) {
                bucket.exact_bins[static_cast<size_t>(bin)].emplace_back(&seg, offset);
            }
        }
    }

    static void index_erase(DevicePool& pool, Segment& seg, size_t offset, size_t size) {
        auto kit = pool.free.find(PoolKey{seg.stream, seg.pool_id, seg.small});
        if (kit == pool.free.end()) return;
        kit->second.all.erase(std::make_tuple(size, offset, &seg));
    }

    // Smallest free block of the (stream, pool_id, small) set that fits ``size``.
    static std::pair<Segment*, size_t> find_free(DevicePool& pool, aclrtStream s,
                                                 MemPoolId pool_id, bool small, size_t size) {
        auto kit = pool.free.find(PoolKey{s, pool_id, small});
        if (kit == pool.free.end()) return {nullptr, 0};
        FreeBucket& bucket = kit->second;
        if (small) {
            const int bin = exact_bin_of(size);
            if (bin >= 0) {
                auto& vec = bucket.exact_bins[static_cast<size_t>(bin)];
                while (!vec.empty()) {
                    auto [seg, offset] = vec.back();
                    vec.pop_back();
                    auto bit = seg->blocks.find(offset);
                    if (bit != seg->blocks.end() && bit->second.free && bit->second.size == size) {
                        return {seg, offset};
                    }
                }
            }
        }
        auto it = bucket.all.lower_bound(std::make_tuple(size, size_t(0), nullptr));
        if (it == bucket.all.end()) return {nullptr, 0};
        return {std::get<2>(*it), std::get<1>(*it)};
    }

    static void reserve(DevicePool& pool, size_t size, size_t requested, Segment& seg,
                        size_t offset) {
        auto it = seg.blocks.find(offset);
        Block& block = it->second;
        const size_t remaining = block.size - size;
        const size_t max_split = alloc_config().max_split_size;
        const bool allowed_split = seg.small || block.size <= max_split;
        const bool split = allowed_split &&
                           (seg.small ? remaining >= kMinBlockSize : remaining > kSmallSize);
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

            if (handle->uses.empty() && handle->deferred.empty()) {
                finish_free(pool, handle);
                recycle_handle(handle);
            } else {
                Pending pending;
                pending.handle = handle;
                for (aclrtStream used : handle->uses) {
                    const uint64_t event = event_create();
                    if (event == 0) {
                        try {
                            stream_synchronize(index, used);
                        } catch (...) {
                        }
                        continue;
                    }
                    try {
                        event_record_on_stream(event, index, used);
                        pending.events.push_back(event);
                    } catch (...) {
                        // Never throw from a DataPtr deleter if a side stream
                        // was already torn down during interpreter shutdown.
                        event_destroy(event);
                    }
                }
                handle->uses.clear();
                for (auto& d : handle->deferred) {
                    if (d && !d->is_complete()) {
                        pending.deferred.push_back(std::move(d));
                    }
                }
                handle->deferred.clear();
                if (pending.events.empty() && pending.deferred.empty()) {
                    finish_free(pool, handle);
                    recycle_handle(handle);
                } else {
                    pool.pending.push_back(std::move(pending));
                }
            }
        }
        prof::mem_record_free(data, static_cast<int64_t>(requested),
                              /*cuda=*/true, index, /*stream=*/-1);
    }

    void record_locked(int /*index*/, void* base, aclrtStream s) {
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

    static void finish_free(DevicePool& pool, Handle* handle) {
        Segment* seg = static_cast<Segment*>(handle->segment);
        Block& block = seg->blocks.at(handle->offset);
        block.free = true;
        block.requested = 0;
        merge_free(pool, *seg, handle->offset);
        refresh_segment(pool, *seg);
    }

    void drain(DevicePool& pool) const {
        auto it = pool.pending.begin();
        while (it != pool.pending.end()) {
            bool ready = true;
            for (uint64_t event : it->events) {
                if (!event_query(event)) {
                    ready = false;
                    break;
                }
            }
            if (ready) {
                for (const auto& d : it->deferred) {
                    if (d && !d->is_complete()) {
                        ready = false;
                        break;
                    }
                }
            }
            if (!ready) {
                ++it;
                continue;
            }
            for (uint64_t event : it->events) event_destroy(event);
            finish_free(pool, it->handle);
            recycle_handle(it->handle);
            it = pool.pending.erase(it);
        }
    }

    void drain_blocking(DevicePool& pool) const {
        for (const auto& item : pool.pending) {
            for (const auto& d : item.deferred) {
                if (d && !d->is_complete()) {
                    d->wait_complete();
                }
            }
        }
        drain(pool);
    }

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

    static void refresh_segment(DevicePool& pool, Segment& seg) {
        const bool pristine = is_whole_free(seg);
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

    static bool is_pool_pinned(const DevicePool& pool, MemPoolId pool_id) {
        if (pool_id == 0) return false;
        auto it = pool.pool_refcounts.find(pool_id);
        return it != pool.pool_refcounts.end() && it->second > 0;
    }

    static bool has_unmappable_vmm_chunks(const Segment& seg) {
        if (!seg.vmm || seg.vmm_chunks.empty() || seg.blocks.empty()) return false;
        for (const VmmChunk& chunk : seg.vmm_chunks) {
            if (chunk.handle == nullptr) continue;
            auto it = seg.blocks.upper_bound(chunk.offset);
            if (it == seg.blocks.begin()) continue;
            --it;
            if (it->first <= chunk.offset && it->second.free &&
                it->first + it->second.size >= chunk.offset + chunk.size) {
                return true;
            }
        }
        return false;
    }

    // Unmap every wholly-free physical VMM chunk (interior or trailing) while
    // keeping live allocations (weights, optimizer states) intact at their VA.
    static bool unmap_vmm_free_chunks(DevicePool& pool, Segment& seg) {
        if (!seg.vmm || seg.vmm_chunks.empty() || seg.blocks.empty()) return false;
        bool unmapped = false;
        ForceDeviceGuard guard(seg.device);
        for (VmmChunk& chunk : seg.vmm_chunks) {
            if (chunk.handle == nullptr) continue;
            auto it = seg.blocks.upper_bound(chunk.offset);
            if (it == seg.blocks.begin()) continue;
            --it;
            const size_t blk_start = it->first;
            const size_t blk_end = blk_start + it->second.size;
            const size_t chunk_start = chunk.offset;
            const size_t chunk_end = chunk_start + chunk.size;
            if (!it->second.free || blk_start > chunk_start || blk_end < chunk_end) {
                continue;
            }
            if (aclrtUnmapMem(seg.base + chunk_start) != ACL_SUCCESS) continue;
            (void)aclrtFreePhysical(chunk.handle);
            chunk.handle = nullptr;
            seg.blocks.erase(it);
            if (chunk_start > blk_start) {
                seg.blocks.emplace(blk_start, Block{chunk_start - blk_start, true, 0});
            }
            if (blk_end > chunk_end) {
                seg.blocks.emplace(chunk_end, Block{blk_end - chunk_end, true, 0});
            }
            bump(pool.stats, seg.small, &PoolStats::reserved_bytes,
                 -static_cast<int64_t>(chunk.size));
            unmapped = true;
        }
        // Trim any trailing unmapped chunks so tail expansion reuses their VA.
        while (!seg.vmm_chunks.empty() && seg.vmm_chunks.back().handle == nullptr) {
            seg.size -= seg.vmm_chunks.back().size;
            seg.vmm_chunks.pop_back();
        }
        if (unmapped) refresh_segment(pool, seg);
        return unmapped;
    }

    // Caller holds mutex_.  Releases wholly-free segments, unmaps all wholly-free
    // VMM physical chunks (interior and trailing), and clears idle op workspaces.
    void release_cached(int index, bool allow_sync) const {
        DevicePool& pool = pools_.at(index);
        if (allow_sync && !pool.pending.empty()) {
            synchronize(index);
            drain_blocking(pool);
            allow_sync = false;
        }
        bool any_seg = false;
        for (auto& owned : pool.segments) {
            if (!is_pool_pinned(pool, owned->pool_id) &&
                (is_whole_free(*owned) || has_unmappable_vmm_chunks(*owned))) {
                any_seg = true;
                break;
            }
        }
        const bool any_ws = detail::has_op_workspaces(index);
        if (!any_seg && !any_ws) return;
        if (allow_sync) {
            synchronize(index);
            drain_blocking(pool);
        }
        if (any_ws) {
            detail::release_op_workspaces(index);
        }
        if (any_seg) {
            auto it = pool.segments.begin();
            while (it != pool.segments.end()) {
                Segment& seg = **it;
                if (is_pool_pinned(pool, seg.pool_id)) {
                    ++it;
                    continue;
                }
                if (is_whole_free(seg)) {
                    const size_t freed_bytes = mapped_bytes(seg);
                    refresh_segment(pool, seg);
                    bump(pool.stats, seg.small, &PoolStats::segment, -1);
                    bump(pool.stats, seg.small, &PoolStats::reserved_bytes,
                         -static_cast<int64_t>(freed_bytes));
                    free_segment_backing(seg);
                    it = pool.segments.erase(it);
                    continue;
                }
                (void)unmap_vmm_free_chunks(pool, seg);
                ++it;
            }
            rebuild_index(pool);
        }
    }

    void release_pool_segments_locked(int index, MemPoolId pool_id) const {
        DevicePool& pool = pools_.at(index);
        bool any = false;
        for (auto& owned : pool.segments) {
            if (owned->pool_id == pool_id && is_whole_free(*owned)) {
                any = true;
                break;
            }
        }
        if (!any) return;
        if (!is_any_stream_capturing()) {
            synchronize(index);
        }
        auto it = pool.segments.begin();
        while (it != pool.segments.end()) {
            Segment& seg = **it;
            if (seg.pool_id != pool_id || !is_whole_free(seg)) {
                ++it;
                continue;
            }
            const size_t freed_bytes = mapped_bytes(seg);
            refresh_segment(pool, seg);
            bump(pool.stats, seg.small, &PoolStats::segment, -1);
            bump(pool.stats, seg.small, &PoolStats::reserved_bytes,
                 -static_cast<int64_t>(freed_bytes));
            free_segment_backing(seg);
            it = pool.segments.erase(it);
        }
        rebuild_index(pool);
    }

    static void rebuild_index(DevicePool& pool) {
        pool.free.clear();
        for (auto& owned : pool.segments) {
            for (auto& [offset, block] : owned->blocks) {
                if (block.free) index_add(pool, *owned, offset, block.size);
            }
        }
    }

    static bool is_whole_free(const Segment& seg) {
        if (!seg.vmm) {
            if (seg.blocks.size() != 1) return false;
            const Block& block = seg.blocks.begin()->second;
            return block.free && block.size == seg.size;
        }
        for (const auto& [offset, block] : seg.blocks) {
            (void)offset;
            if (!block.free) return false;
        }
        return true;
    }

public:
    static CachingAllocator& instance() {
        static auto* allocator = new CachingAllocator();
        return *allocator;
    }

private:
    mutable std::mutex mutex_;
    mutable std::array<DevicePool, kMaxDevices> pools_;
    mutable std::unordered_map<void*, Handle*> live_;  // allocation base -> handle
    mutable std::vector<Handle*> free_handles_;
};

static ::tensorplay::detail::AllocatorRegisterer g_register_allocator(
    DeviceType::PrivateUse1, &CachingAllocator::instance());

std::atomic<MemPoolId> g_next_pool_id{1};

} // namespace

Allocator* allocator() { return &CachingAllocator::instance(); }

MemoryStats memory_stats(int index) { return CachingAllocator::instance().stats(index); }

void reset_peak_memory_stats(int index) { CachingAllocator::instance().reset_peak(index); }

void reset_accumulated_memory_stats(int index) {
    CachingAllocator::instance().reset_accumulated(index);
}

void empty_cache() { CachingAllocator::instance().empty_cache(); }

void empty_cache_device(int index) { CachingAllocator::instance().empty_cache_device(index); }

void record_stream(int index, void* base) {
    if (base == nullptr) return;
    CachingAllocator::instance().record(index, base, current_stream(index));
}

void record_stream_on(int index, void* base, void* stream) {
    if (base == nullptr) return;
    aclrtStream s = stream != nullptr ? reinterpret_cast<aclrtStream>(stream) : current_stream(index);
    CachingAllocator::instance().record(index, base, s);
}

void record_deferred_use(int index, void* base, std::shared_ptr<DeferredReady> ready) {
    if (base == nullptr || !ready) return;
    CachingAllocator::instance().record_deferred(index, base, std::move(ready));
}

void on_stream_destroyed(int index, void* stream) {
    if (stream == nullptr) return;
    CachingAllocator::instance().on_stream_destroyed(index, reinterpret_cast<aclrtStream>(stream));
}

MemPoolId next_mem_pool_id() {
    return g_next_pool_id.fetch_add(1, std::memory_order_relaxed);
}

void begin_allocate_to_pool(int index, MemPoolId pool_id) {
    if (index < 0) index = current_device();
    CachingAllocator::instance().begin_pool(index, pool_id);
}

void end_allocate_to_pool(int index, MemPoolId pool_id) {
    if (index < 0) index = current_device();
    CachingAllocator::instance().end_pool(index, pool_id);
}

void release_mem_pool(int index, MemPoolId pool_id) {
    if (index < 0) index = current_device();
    CachingAllocator::instance().release_pool(index, pool_id);
}

int64_t mem_pool_use_count(int index, MemPoolId pool_id) {
    if (index < 0) index = current_device();
    return CachingAllocator::instance().pool_use_count(index, pool_id);
}

MemPoolId current_mem_pool(int index) {
    if (index < 0) index = current_device();
    return thread_pool_state().current[index];
}

bool expandable_segments_enabled() {
    return CachingAllocator::instance().is_expandable_enabled();
}

void* raw_alloc(size_t nbytes, int index) {
    return CachingAllocator::instance().raw_alloc(nbytes, index);
}

void raw_delete(void* ptr) {
    CachingAllocator::instance().raw_delete(ptr);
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
