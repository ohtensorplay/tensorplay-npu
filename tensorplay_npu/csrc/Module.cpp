// C entry points the Python package and Triton-Ascend bridge call through
// ctypes / dlsym(RTLD_DEFAULT).  Targets TensorPlay StableABI v1.0 cleanly.

#include <cstdint>
#include <cstring>
#include <exception>
#include <string>

#include "AscendAllocator.h"
#include "AscendGraph.h"
#include "AscendOpApi.h"
#include "AscendPinnedAllocator.h"
#include "AscendRuntime.h"
#include "CpuFallback.h"
#include "tensorplay/stable/c_api.h"

using namespace tensorplay;

namespace {

thread_local std::string t_last_error;

int set_last_error(const char* msg) noexcept {
    t_last_error = msg != nullptr ? msg : "unknown NPU runtime error";
    return 1;
}

template <typename Fn>
int guarded(Fn&& fn) noexcept {
    try {
        t_last_error.clear();
        fn();
        return 0;
    } catch (const std::exception& e) {
        return set_last_error(e.what());
    } catch (...) {
        return set_last_error("unknown NPU runtime exception");
    }
}

} // namespace

extern "C" {

const char* tp_npu_last_error() { return t_last_error.c_str(); }

// Called once after the library is loaded: verifies StableABI v1.0 and
// registers host fallbacks for operators lacking a native PrivateUse1 kernel.
int tp_npu_init() {
    uint32_t major = 0, minor = 0;
    if (tp_stable_abi_version(&major, &minor) != TP_OK ||
        major != TP_STABLE_ABI_VERSION_MAJOR) {
        return set_last_error("TensorPlay StableABI major version mismatch");
    }
    int32_t count = 0;
    if (tp_stable_register_host_fallbacks(TP_DISPATCH_PRIVATEUSE1, &count) != TP_OK) {
        return set_last_error(tp_stable_last_error());
    }
    return 0;
}

int tp_npu_device_count() { return npu::device_count(); }

// Number of int64 values tp_npu_memory_stats fills.
int tp_npu_memory_stat_count() { return npu::kMemoryStatCount; }

void tp_npu_memory_stats(int index, int64_t* out) { npu::write_memory_stats(index, out); }

void tp_npu_reset_peak_memory_stats(int index) { npu::reset_peak_memory_stats(index); }

void tp_npu_reset_accumulated_memory_stats(int index) {
    npu::reset_accumulated_memory_stats(index);
}

int tp_npu_expandable_segments_enabled() {
    return npu::expandable_segments_enabled() ? 1 : 0;
}

// Register shared libraries exporting Ascend C custom operators so their
// aclnn entry points resolve; ``paths`` is ':'-separated.
int tp_npu_load_custom_ops(const char* paths) {
    try {
        npu::load_custom_op_libraries(paths);
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return 2;
    } catch (...) {
        set_last_error("unknown error loading custom operator libraries");
        return 2;
    }
}

void tp_npu_empty_cache() { npu::empty_cache(); }

void tp_npu_record_stream(void* base, int index) { npu::record_stream(index, base); }

void tp_npu_record_stream_on(void* base, int index, uint64_t stream_handle) {
    npu::record_stream_on(index, base, reinterpret_cast<void*>(stream_handle));
}

void tp_npu_empty_pinned_cache() { npu::empty_pinned_cache(); }

int tp_npu_is_pinned_ptr(const void* data) { return npu::is_pinned_ptr(data) ? 1 : 0; }

// Direct raw caching-allocator & launch-flush ABI (used by Python runtime and
// Triton-Ascend 3.6 npu_utils.so via dlsym(RTLD_DEFAULT)).
void* tp_npu_raw_alloc(uint64_t nbytes, int device) {
    try {
        const int index = device < 0 ? npu::current_device() : device;
        return npu::raw_alloc(static_cast<size_t>(nbytes), index);
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return nullptr;
    } catch (...) {
        set_last_error("unknown error in tp_npu_raw_alloc");
        return nullptr;
    }
}

void tp_npu_raw_delete(void* ptr) {
    try {
        npu::raw_delete(ptr);
    } catch (...) {
    }
}

void tp_npu_flush_launches(int device) {
    try {
        const int index = device < 0 ? npu::current_device() : device;
        npu::flush_launches(index);
    } catch (...) {
    }
}

// Streams.
uint64_t tp_npu_current_stream(int index) {
    try {
        return reinterpret_cast<uint64_t>(npu::current_stream(index));
    } catch (...) {
        return 0;
    }
}

uint64_t tp_npu_default_stream(int index) {
    try {
        return reinterpret_cast<uint64_t>(npu::default_stream(index));
    } catch (...) {
        return 0;
    }
}

uint64_t tp_npu_stream_create(int index) {
    try {
        return reinterpret_cast<uint64_t>(npu::create_stream(index));
    } catch (...) {
        return 0;
    }
}

void tp_npu_stream_destroy(uint64_t value, int index) {
    try {
        npu::destroy_stream(index, reinterpret_cast<aclrtStream>(value));
    } catch (...) {
    }
}

void tp_npu_set_current_stream(int index, uint64_t value) {
    npu::set_current_stream(index, reinterpret_cast<aclrtStream>(value));
}

void tp_npu_stream_synchronize(uint64_t value, int index) {
    npu::stream_synchronize(index, reinterpret_cast<aclrtStream>(value));
}

int tp_npu_stream_query(uint64_t value, int index) {
    return npu::stream_query(index, reinterpret_cast<aclrtStream>(value)) ? 1 : 0;
}

void tp_npu_stream_wait_event(uint64_t value, uint64_t event, int index) {
    npu::stream_wait_event(index, reinterpret_cast<aclrtStream>(value), event);
}

const char* tp_npu_device_name() { return npu::device_name(); }

// Peer-to-peer (HCCS) queries and transfers.
int tp_npu_can_device_access_peer(int device, int peer_device) {
    try {
        return npu::can_access_peer(device, peer_device) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int tp_npu_enable_peer_access(int device, int peer_device) {
    try {
        return npu::enable_peer_access(device, peer_device) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

// Events.
uint64_t tp_npu_event_create(int blocking) { return npu::event_create(blocking != 0); }
void tp_npu_event_record(uint64_t event, int index) { npu::event_record(event, index); }
void tp_npu_event_record_on_stream(uint64_t event, int index, uint64_t value) {
    npu::event_record_on_stream(event, index, reinterpret_cast<aclrtStream>(value));
}
void tp_npu_event_synchronize(uint64_t event) { npu::event_synchronize(event); }
int tp_npu_event_query(uint64_t event) { return npu::event_query(event) ? 1 : 0; }
double tp_npu_event_elapsed_ms(uint64_t start, uint64_t end) {
    return npu::event_elapsed_ms(start, end);
}
void tp_npu_event_destroy(uint64_t event) { npu::event_destroy(event); }

// Private memory pools (ACLGraph / tp.npu.MemPool).
uint64_t tp_npu_next_mem_pool_id() { return npu::next_mem_pool_id(); }

int tp_npu_begin_allocate_to_pool(int index, uint64_t pool_id) {
    return guarded([&] { npu::begin_allocate_to_pool(index, pool_id); });
}

int tp_npu_end_allocate_to_pool(int index, uint64_t pool_id) {
    return guarded([&] { npu::end_allocate_to_pool(index, pool_id); });
}

int tp_npu_release_mem_pool(int index, uint64_t pool_id) {
    return guarded([&] { npu::release_mem_pool(index, pool_id); });
}

int64_t tp_npu_mem_pool_use_count(int index, uint64_t pool_id) {
    try {
        return npu::mem_pool_use_count(index, pool_id);
    } catch (...) {
        return 0;
    }
}

// Native ACLGraph (aclmdlRI) entry points.
uint64_t tp_npu_graph_create() {
    try {
        return reinterpret_cast<uint64_t>(new npu::AscendGraph());
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return 0;
    } catch (...) {
        set_last_error("unknown error creating NPUGraph");
        return 0;
    }
}

void tp_npu_graph_destroy(uint64_t handle) {
    if (handle == 0) return;
    delete reinterpret_cast<npu::AscendGraph*>(handle);
}

int tp_npu_graph_capture_begin(uint64_t handle, uint64_t pool_id, const char* mode,
                               uint64_t stream_handle) {
    return guarded([&] {
        TP_CHECK(handle != 0, "null NPUGraph handle");
        auto* graph = reinterpret_cast<npu::AscendGraph*>(handle);
        graph->capture_begin(pool_id, npu::parse_capture_mode(mode),
                             reinterpret_cast<aclrtStream>(stream_handle));
    });
}

int tp_npu_graph_capture_end(uint64_t handle) {
    return guarded([&] {
        TP_CHECK(handle != 0, "null NPUGraph handle");
        reinterpret_cast<npu::AscendGraph*>(handle)->capture_end();
    });
}

int tp_npu_graph_instantiate(uint64_t handle) {
    return guarded([&] {
        TP_CHECK(handle != 0, "null NPUGraph handle");
        reinterpret_cast<npu::AscendGraph*>(handle)->instantiate();
    });
}

int tp_npu_graph_replay(uint64_t handle, uint64_t stream_handle) {
    return guarded([&] {
        TP_CHECK(handle != 0, "null NPUGraph handle");
        reinterpret_cast<npu::AscendGraph*>(handle)->replay(
            reinterpret_cast<aclrtStream>(stream_handle));
    });
}

int tp_npu_graph_update(uint64_t handle) {
    return guarded([&] {
        TP_CHECK(handle != 0, "null NPUGraph handle");
        reinterpret_cast<npu::AscendGraph*>(handle)->update();
    });
}

int tp_npu_graph_reset(uint64_t handle) {
    return guarded([&] {
        if (handle == 0) return;
        reinterpret_cast<npu::AscendGraph*>(handle)->reset();
    });
}

uint64_t tp_npu_graph_pool_id(uint64_t handle) {
    if (handle == 0) return 0;
    return reinterpret_cast<npu::AscendGraph*>(handle)->pool_id();
}

int tp_npu_graph_device(uint64_t handle) {
    if (handle == 0) return -1;
    return reinterpret_cast<npu::AscendGraph*>(handle)->device_index();
}

int tp_npu_graph_enable_debug_mode(uint64_t handle) {
    return guarded([&] {
        TP_CHECK(handle != 0, "null NPUGraph handle");
        reinterpret_cast<npu::AscendGraph*>(handle)->enable_debug_mode();
    });
}

int tp_npu_graph_debug_dump(uint64_t handle, const char* path, int verbose) {
    return guarded([&] {
        TP_CHECK(handle != 0, "null NPUGraph handle");
        reinterpret_cast<npu::AscendGraph*>(handle)->debug_dump(path, verbose != 0);
    });
}

int tp_npu_is_current_stream_capturing(int index) {
    try {
        return npu::is_current_stream_capturing(index) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

// Per-operator host-fallback counts: operators the backend still lacks.
void tp_npu_set_host_call_counting(int enabled) {
    cpu_fallback::set_host_call_counting(enabled != 0);
}

void tp_npu_reset_host_call_counts() { cpu_fallback::reset_host_call_counts(); }

int tp_npu_host_call_count_count() {
    return static_cast<int>(cpu_fallback::host_call_counts().size());
}

int tp_npu_host_call_counts(char* names, int name_stride, int64_t* counts, int max_entries) {
    const auto entries = cpu_fallback::host_call_counts();
    int written = 0;
    for (const auto& entry : entries) {
        if (written >= max_entries) break;
        char* slot = names + static_cast<ptrdiff_t>(written) * name_stride;
        const size_t limit = name_stride > 0 ? static_cast<size_t>(name_stride - 1) : 0;
        const size_t length = entry.first.size() < limit ? entry.first.size() : limit;
        std::memcpy(slot, entry.first.data(), length);
        slot[length] = '\0';
        counts[written] = entry.second;
        ++written;
    }
    return written;
}

} // extern "C"
