#include "AscendRuntime.h"

#include "AscendOpApi.h"

#include <array>
#include <atomic>
#include <mutex>

namespace tensorplay {
namespace npu {

namespace {

constexpr int kMaxDevices = 64;

std::array<std::atomic<aclrtStream>, kMaxDevices> g_default_streams{};
std::mutex g_stream_lock;

// The stream each thread selected per device; a null entry means the
// device's default stream.
thread_local std::array<aclrtStream, kMaxDevices> t_current_streams{};

// Bringing the runtime up is a process-wide, one-time step.  A process in
// which another library already did it answers with an error here; the
// runtime is usable either way.
void runtime_init() {
    static std::once_flag flag;
    std::call_once(flag, [] { (void)aclInit(nullptr); });
}

// The device this thread is set to, as far as this backend knows.  The
// runtime keeps the same value per thread, so the cache saves a call per
// kernel.
int& thread_device() {
    thread_local int cached = -1;
    return cached;
}

// Launches queued on the per-device worker have not reached the stream yet.
// Anything the calling thread issues to that stream has to be ordered behind
// them, so flush first.  Cheap when the queue is empty: an idle worker needs
// no hand-off, only the tasks that are still queued or running do.
inline void flush_launches(int index) {
    if (detail::TaskQueue::idle(index)) return;
    detail::TaskQueue::get().wait(index);
}

void check_index(int index) {
    const int count = device_count();
    TP_CHECK(index >= 0 && index < count, "invalid NPU device index ", index, " (",
             count, " device(s) visible)");
}

} // namespace

int device_count() noexcept {
    static const int count = [] {
        runtime_init();
        uint32_t n = 0;
        if (aclrtGetDeviceCount(&n) != ACL_SUCCESS) return 0;
        return static_cast<int>(n < kMaxDevices ? n : kMaxDevices);
    }();
    return count;
}

int current_device() {
    int& cached = thread_device();
    if (cached >= 0) return cached;
    runtime_init();
    int32_t device = 0;
    if (aclrtGetDevice(&device) != ACL_SUCCESS) {
        // A thread that has not used the device yet starts on device 0.
        (void)aclrtSetDevice(0);
        device = 0;
    }
    cached = device;
    return cached;
}

void set_device(int index) {
    check_index(index);
    int& cached = thread_device();
    if (cached == index) return;
    TP_ACL_CHECK(aclrtSetDevice(index));
    cached = index;
}

int index_of(const Device& device) {
    return device.index() < 0 ? current_device() : static_cast<int>(device.index());
}

DeviceGuard::DeviceGuard(int index) : previous_(current_device()), current_(index) {
    if (current_ != previous_) set_device(current_);
}

DeviceGuard::~DeviceGuard() {
    if (current_ != previous_) {
        aclrtSetDevice(previous_);
        thread_device() = previous_;
    }
}

aclrtStream default_stream(int index) {
    check_index(index);
    aclrtStream s = g_default_streams[index].load(std::memory_order_acquire);
    if (s != nullptr) return s;
    std::lock_guard<std::mutex> lock(g_stream_lock);
    s = g_default_streams[index].load(std::memory_order_relaxed);
    if (s == nullptr) {
        DeviceGuard guard(index);
        TP_ACL_CHECK(aclrtCreateStream(&s));
        g_default_streams[index].store(s, std::memory_order_release);
    }
    return s;
}

aclrtStream current_stream(int index) {
    check_index(index);
    aclrtStream s = t_current_streams[index];
    return s != nullptr ? s : default_stream(index);
}

void set_current_stream(int index, aclrtStream value) {
    check_index(index);
    TP_CHECK(value != nullptr, "cannot select a null NPU stream");
    t_current_streams[index] = value;
}

aclrtStream create_stream(int index) {
    check_index(index);
    DeviceGuard guard(index);
    aclrtStream s = nullptr;
    TP_ACL_CHECK(aclrtCreateStream(&s));
    return s;
}

void destroy_stream(int index, aclrtStream value) {
    if (value == nullptr) return;
    check_index(index);
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtDestroyStream(value));
}

bool stream_query(int index, aclrtStream value) {
    check_index(index);
    flush_launches(index);
    DeviceGuard guard(index);
    aclrtStreamStatus status = ACL_STREAM_STATUS_COMPLETE;
    TP_ACL_CHECK(aclrtStreamQuery(value, &status));
    return status == ACL_STREAM_STATUS_COMPLETE;
}

void stream_synchronize(int index, aclrtStream value) {
    // Queued launches must reach the stream before the host waits on it.
    detail::TaskQueue::get().drain(index);
    check_index(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtSynchronizeStream(value));
}

void stream_wait_event(int index, aclrtStream value, uint64_t event) {
    if (event == 0) return;
    check_index(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtStreamWaitEvent(value, reinterpret_cast<aclrtEvent>(event)));
}

aclrtStream stream(int index) { return current_stream(index); }

void synchronize(int index) {
    // Queued launches must have run before the device-level sync, otherwise
    // a host read would race the worker thread still setting the stream up.
    detail::TaskQueue::get().drain(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtSynchronizeDevice());
}

// A blocking transfer orders itself by waiting for the stream and then copying
// with the synchronous interface, the way the reference backend does it.  The
// other ordering, an asynchronous copy followed by a stream wait, costs a full
// completion round trip on this platform (hundreds of microseconds once the
// stream holds any work) instead of the copy's own few microseconds.
void copy_to_device(void* device_dst, const void* host_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtSynchronizeStream(stream(index)));
    // The source is ordinary host memory the caller may free on return.
    TP_ACL_CHECK(aclrtMemcpy(device_dst, nbytes, host_src, nbytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

void copy_to_host(void* host_dst, const void* device_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    // The wait is what makes the read see the queued writes; the synchronous
    // copy then costs only its own few microseconds.  A copy without the wait
    // is faster but returns whatever the device held before the queue ran.
    TP_ACL_CHECK(aclrtSynchronizeStream(stream(index)));
    TP_ACL_CHECK(aclrtMemcpy(host_dst, nbytes, device_src, nbytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

void copy_to_device_async(void* device_dst, const void* host_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtMemcpyAsync(device_dst, nbytes, const_cast<void*>(host_src), nbytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE, stream(index)));
}

void copy_to_host_async(void* host_dst, const void* device_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtMemcpyAsync(host_dst, nbytes, const_cast<void*>(device_src), nbytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST, stream(index)));
}

void copy_on_device(void* dst, const void* src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtMemcpyAsync(dst, nbytes, const_cast<void*>(src), nbytes,
                                  ACL_MEMCPY_DEVICE_TO_DEVICE, stream(index)));
}

void memset_on_device(void* dst, int32_t value, size_t nbytes, int index) {
    if (nbytes == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtMemsetAsync(dst, nbytes, value, nbytes, stream(index)));
}

std::pair<size_t, size_t> memory_info(int index) {
    DeviceGuard guard(index);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes) != ACL_SUCCESS) {
        TP_ACL_CHECK(aclrtGetMemInfo(ACL_DDR_MEM, &free_bytes, &total_bytes));
    }
    return {free_bytes, total_bytes};
}

const char* device_name() {
    runtime_init();
    const char* name = aclrtGetSocName();
    return name == nullptr ? "" : name;
}

uint64_t event_create(bool blocking) {
    runtime_init();
    aclrtEvent event = nullptr;
    const aclError ret = blocking
        ? aclrtCreateEventWithFlag(&event, ACL_EVENT_SYNC)
        : aclrtCreateEvent(&event);
    if (ret != ACL_SUCCESS) return 0;
    return reinterpret_cast<uint64_t>(event);
}

void event_record(uint64_t event, int index) {
    if (event == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtRecordEvent(reinterpret_cast<aclrtEvent>(event), stream(index)));
}

void event_record_on_stream(uint64_t event, int index, aclrtStream value) {
    if (event == 0 || value == nullptr) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtRecordEvent(reinterpret_cast<aclrtEvent>(event), value));
}

void event_synchronize(uint64_t event) {
    if (event == 0) return;
    TP_ACL_CHECK(aclrtSynchronizeEvent(reinterpret_cast<aclrtEvent>(event)));
}

bool event_query(uint64_t event) {
    if (event == 0) return true;
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_COMPLETE;
    TP_ACL_CHECK(aclrtQueryEventStatus(reinterpret_cast<aclrtEvent>(event), &status));
    return status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
}

double event_elapsed_ms(uint64_t start, uint64_t end) {
    if (start == 0 || end == 0) return 0.0;
    float milliseconds = 0.0f;
    TP_ACL_CHECK(aclrtEventElapsedTime(
        &milliseconds, reinterpret_cast<aclrtEvent>(start),
        reinterpret_cast<aclrtEvent>(end)));
    return static_cast<double>(milliseconds);
}

void event_destroy(uint64_t event) {
    if (event == 0) return;
    (void)aclrtDestroyEvent(reinterpret_cast<aclrtEvent>(event));
}

} // namespace npu
} // namespace tensorplay
