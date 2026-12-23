// C entry points the Python package calls through ctypes.

#include <cstdint>
#include <cstring>

#include "AscendAllocator.h"
#include "AscendOpApi.h"
#include "AscendPinnedAllocator.h"
#include "AscendRuntime.h"

#if __has_include("tensorplay/stable/c_api.h")
#include "tensorplay/stable/c_api.h"
#define TP_NPU_INIT_USE_STABLE_ABI 1
#else
#include "CpuFallback.h"
#define TP_NPU_INIT_USE_STABLE_ABI 0
#endif

using namespace tensorplay;

extern "C" {

// Called once after the library is loaded: every operator that still has
// no kernel for the device runs through the host.
int tp_npu_init() {
#if TP_NPU_INIT_USE_STABLE_ABI
    uint32_t major = 0, minor = 0;
    if (tp_stable_abi_version(&major, &minor) != TP_OK ||
        major != TP_STABLE_ABI_VERSION_MAJOR) {
        return 1;
    }
    int32_t count = 0;
    return tp_stable_register_host_fallbacks(TP_DISPATCH_PRIVATEUSE1, &count) == TP_OK ? 0 : 1;
#else
    try {
        cpu_fallback::register_host_fallbacks(DispatchKey::PrivateUse1);
        return 0;
    } catch (...) {
        return 1;
    }
#endif
}

int tp_npu_device_count() { return npu::device_count(); }

// Number of int64 values tp_npu_memory_stats fills.
int tp_npu_memory_stat_count() { return npu::kMemoryStatCount; }

void tp_npu_memory_stats(int index, int64_t* out) { npu::write_memory_stats(index, out); }

void tp_npu_reset_peak_memory_stats(int index) { npu::reset_peak_memory_stats(index); }

void tp_npu_reset_accumulated_memory_stats(int index) {
    npu::reset_accumulated_memory_stats(index);
}

// Register shared libraries exporting Ascend C custom operators so their
// aclnn entry points resolve; ``paths`` is ':'-separated.
int tp_npu_load_custom_ops(const char* paths) {
    try {
        npu::load_custom_op_libraries(paths);
        return 0;
    } catch (...) {
        return 2;
    }
}

void tp_npu_empty_cache() { npu::empty_cache(); }

// Record that the allocation based at ``base`` is used by the current stream
// of ``index``, so the allocator defers reuse until that stream drains.
void tp_npu_record_stream(void* base, int index) { npu::record_stream(index, base); }

void tp_npu_empty_pinned_cache() { npu::empty_pinned_cache(); }

int tp_npu_is_pinned_ptr(const void* data) { return npu::is_pinned_ptr(data) ? 1 : 0; }

// Raw handle of the stream the calling thread issues its work on, for a
// kernel launcher that takes the stream as an opaque pointer.  Zero means the
// stream could not be created.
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

// Name the vendor reports for the SoC, or an empty string when unavailable.
const char* tp_npu_device_name() { return npu::device_name(); }

// Stream-timestamped events used to time and order work.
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

// Per-operator host-fallback counts: operators the backend still lacks.
void tp_npu_set_host_call_counting(int enabled) {
    cpu_fallback::set_host_call_counting(enabled != 0);
}

void tp_npu_reset_host_call_counts() { cpu_fallback::reset_host_call_counts(); }

int tp_npu_host_call_count_count() {
    return static_cast<int>(cpu_fallback::host_call_counts().size());
}

// Writes up to ``max_entries`` (name, count) pairs, one name per
// ``name_stride`` bytes; returns how many were written.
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
