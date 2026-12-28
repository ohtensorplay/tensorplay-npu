// Caching allocator for pinned host memory.
//
// A host buffer allocated with aclrtMallocHost can take part in a genuinely
// asynchronous copy: the transfer is queued on the device's stream and the
// host does not wait for it.  Freeing the buffer while such a copy is in
// flight would pull the memory out from under the device, so a buffer that
// was used by a stream is freed only after that stream's work has drained.
// Buffers are kept and handed out again, because the allocation call is not
// cheap.

#include "AscendPinnedAllocator.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "AscendRuntime.h"

namespace tensorplay {
namespace npu {

namespace {

constexpr size_t kPinnedRound = 4096;

struct PinnedBlock {
    void* ptr = nullptr;
    size_t size = 0;
    int device = 0;
    // (device index, stream) pairs that copied through the block.
    std::vector<std::pair<int, aclrtStream>> uses;
};

// A buffer freed while a stream still had work on it; the block is cached
// again once the events recorded on that stream complete.
struct Pending {
    PinnedBlock* block;
    std::vector<uint64_t> events;
};

class PinnedAllocatorState {
public:
    static PinnedAllocatorState& instance() {
        // Leaked: buffers can be released during interpreter shutdown.
        static auto* state = new PinnedAllocatorState();
        return *state;
    }

    PinnedBlock* allocate(size_t nbytes, int index) {
        const size_t size = round(nbytes);
        std::lock_guard<std::mutex> lock(mutex_);
        drain();
        auto it = cache_.lower_bound(size);
        if (it != cache_.end()) {
            PinnedBlock* block = it->second;
            cache_.erase(it);
            block->device = index;
            block->uses.clear();
            live_[reinterpret_cast<std::uintptr_t>(block->ptr)] = block;
            return block;
        }
        void* ptr = nullptr;
        {
            DeviceGuard guard(index);
            TP_ACL_CHECK(aclrtMallocHost(&ptr, size));
        }
        auto* block = new PinnedBlock{ptr, size, index, {}};
        live_[reinterpret_cast<std::uintptr_t>(ptr)] = block;
        return block;
    }

    void release(PinnedBlock* block) {
        if (block == nullptr) return;
        std::lock_guard<std::mutex> lock(mutex_);
        drain();
        live_.erase(reinterpret_cast<std::uintptr_t>(block->ptr));
        if (block->uses.empty()) {
            cache_.emplace(block->size, block);
            return;
        }
        Pending pending;
        pending.block = block;
        for (const auto& [index, stream] : block->uses) {
            const uint64_t event = event_create();
            if (event == 0) {
                try {
                    stream_synchronize(index, stream);
                } catch (...) {
                }
                continue;
            }
            try {
                event_record_on_stream(event, index, stream);
                pending.events.push_back(event);
            } catch (...) {
                event_destroy(event);
            }
        }
        block->uses.clear();
        if (pending.events.empty()) {
            cache_.emplace(block->size, block);
        } else {
            pending_.push_back(std::move(pending));
        }
    }

    void record(void* base, int index, aclrtStream stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        PinnedBlock* block = live_block(base);
        if (block == nullptr) return;
        for (const auto& use : block->uses) {
            if (use.first == index && use.second == stream) return;
        }
        block->uses.emplace_back(index, stream);
    }

    bool is_pinned(const void* base) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return live_block(base) != nullptr;
    }

    void on_stream_destroyed(int index, aclrtStream stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& [addr, block] : live_) {
            (void)addr;
            auto& uses = block->uses;
            uses.erase(std::remove_if(uses.begin(), uses.end(),
                                      [&](const std::pair<int, aclrtStream>& u) {
                                          return u.first == index && u.second == stream;
                                      }),
                       uses.end());
        }
        drain();
    }

    void empty_cache() {
        std::lock_guard<std::mutex> lock(mutex_);
        drain();
        for (auto& [size, block] : cache_) {
            (void)size;
            free_block(block);
        }
        cache_.clear();
    }

private:
    // Resolve a data pointer inside a live block; a view carries an offset.
    PinnedBlock* live_block(const void* ptr) const {
        const auto address = reinterpret_cast<std::uintptr_t>(ptr);
        auto it = live_.upper_bound(address);
        if (it == live_.begin()) return nullptr;
        --it;
        PinnedBlock* block = it->second;
        const auto base = reinterpret_cast<std::uintptr_t>(block->ptr);
        return address < base + block->size ? block : nullptr;
    }

    static size_t round(size_t nbytes) {
        if (nbytes == 0) return kPinnedRound;
        return (nbytes + kPinnedRound - 1) / kPinnedRound * kPinnedRound;
    }

    void drain() {
        auto it = pending_.begin();
        while (it != pending_.end()) {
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
            PinnedBlock* block = it->block;
            cache_.emplace(block->size, block);
            it = pending_.erase(it);
        }
    }

    static void free_block(PinnedBlock* block) {
        DeviceGuard guard(block->device);
        (void)aclrtFreeHost(block->ptr);
        delete block;
    }

    mutable std::mutex mutex_;
    std::multimap<size_t, PinnedBlock*> cache_;
    std::map<std::uintptr_t, PinnedBlock*> live_;
    std::vector<Pending> pending_;
};

void release_pinned(void* ctx) {
    if (ctx == nullptr) return;
    PinnedAllocatorState::instance().release(static_cast<PinnedBlock*>(ctx));
}

class PinnedAllocator final : public Allocator {
public:
    DataPtr allocate(size_t nbytes) const override {
        if (nbytes == 0) return DataPtr(nullptr, nullptr, Device(DeviceType::CPU));
        const int index = current_device();
        PinnedBlock* block = PinnedAllocatorState::instance().allocate(nbytes, index);
        return DataPtr(block->ptr, block, &release_pinned, Device(DeviceType::CPU));
    }
};

} // namespace

Allocator* pinned_allocator() {
    static auto* allocator = new PinnedAllocator();
    return allocator;
}

bool is_pinned_ptr(const void* data) {
    if (data == nullptr) return false;
    return PinnedAllocatorState::instance().is_pinned(data);
}

void record_pinned_stream(int index, void* base) {
    if (base == nullptr) return;
    PinnedAllocatorState::instance().record(base, index, current_stream(index));
}

void empty_pinned_cache() { PinnedAllocatorState::instance().empty_cache(); }

void on_pinned_stream_destroyed(int index, void* stream) {
    if (stream == nullptr) return;
    PinnedAllocatorState::instance().on_stream_destroyed(
        index, reinterpret_cast<aclrtStream>(stream));
}

} // namespace npu
} // namespace tensorplay