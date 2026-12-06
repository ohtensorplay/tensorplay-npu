// C entry points the Python package calls through ctypes.

#include <cstdint>

#include "AscendAllocator.h"
#include "AscendOpApi.h"
#include "AscendRuntime.h"
#include "CpuFallback.h"

using namespace tensorplay;

extern "C" {

// Called once after the library is loaded: every operator that still has
// no kernel for the device runs through the host.
int tp_npu_init() {
    try {
        cpu_fallback::register_host_fallbacks(DispatchKey::PrivateUse1);
        return 0;
    } catch (...) {
        return 1;
    }
}

int tp_npu_device_count() { return npu::device_count(); }

// allocated, reserved, peak allocated, peak reserved (bytes).
void tp_npu_memory_stats(int index, int64_t* out) {
    const npu::MemoryStats stats = npu::memory_stats(index);
    out[0] = stats.allocated;
    out[1] = stats.reserved;
    out[2] = stats.peak_allocated;
    out[3] = stats.peak_reserved;
}

void tp_npu_reset_peak_memory_stats(int index) { npu::reset_peak_memory_stats(index); }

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

// Raw handle of the stream this backend issues work on, for a kernel launcher
// that takes the stream as an opaque pointer.  Zero means the stream could not
// be created.
uint64_t tp_npu_current_stream(int index) {
    try {
        return reinterpret_cast<uint64_t>(npu::stream(index));
    } catch (...) {
        return 0;
    }
}

// Name the vendor reports for the SoC, or an empty string when unavailable.
const char* tp_npu_device_name() { return npu::device_name(); }

// Stream-timestamped events used to time compiled kernels.
uint64_t tp_npu_event_create() { return npu::event_create(); }
void tp_npu_event_record(uint64_t event, int index) { npu::event_record(event, index); }
void tp_npu_event_synchronize(uint64_t event) { npu::event_synchronize(event); }
double tp_npu_event_elapsed_ms(uint64_t start, uint64_t end) {
    return npu::event_elapsed_ms(start, end);
}
void tp_npu_event_destroy(uint64_t event) { npu::event_destroy(event); }

} // extern "C"
