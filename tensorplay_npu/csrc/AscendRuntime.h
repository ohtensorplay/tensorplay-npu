#pragma once

// Ascend runtime glue: error checking, per-device streams, thread-local device
// state, direct dual-chip P2P transfers, ACLGraph capture tracking, and events.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

#include <acl/acl.h>

#include "Device.h"
#include "Exception.h"

namespace tensorplay {
namespace npu {

#define TP_ACL_CHECK(expr)                                                     \
    do {                                                                       \
        const aclError tp_acl_status = (expr);                                 \
        TP_CHECK(tp_acl_status == ACL_SUCCESS, "Ascend runtime error: ",       \
                 aclGetRecentErrMsg(), " (", #expr, ", code=",                 \
                 static_cast<int>(tp_acl_status), ")");                        \
    } while (0)

// Number of visible Ascend devices (0 when the driver is absent).
int device_count() noexcept;

int current_device();
void set_device(int index);

// Device index a tensor on this backend lives on (a negative index means
// the current device).
int index_of(const Device& device);

// Make ``index`` the current device for the guard's lifetime.
class DeviceGuard {
public:
    explicit DeviceGuard(int index);
    explicit DeviceGuard(const Device& device) : DeviceGuard(index_of(device)) {}
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

private:
    int previous_;
    int current_;
};

// Like DeviceGuard, but always verifies CANN's live aclrtGetDevice() so cold
// VMM operations stay immune to external libraries calling aclrtSetDevice().
class ForceDeviceGuard {
public:
    explicit ForceDeviceGuard(int index);
    ~ForceDeviceGuard();
    ForceDeviceGuard(const ForceDeviceGuard&) = delete;
    ForceDeviceGuard& operator=(const ForceDeviceGuard&) = delete;

private:
    int previous_;
    int current_;
};

// Drain any pipelined aclnn launches queued for ``index`` so subsequent
// direct runtime / Triton / HCCL / ACLGraph calls stay strictly ordered.
void flush_launches(int index);

// Streams.  Every device has a default stream, created on first use, and
// each thread selects the stream its work is issued to; the selection starts
// out as the device's default.  ``stream`` is that selected stream, so the
// kernels, copies and allocator reuse of a thread stay in program order.
aclrtStream default_stream(int index);
aclrtStream current_stream(int index);
void set_current_stream(int index, aclrtStream value);
// A stream of the thread's own, independent of the default one; the caller
// destroys it with ``destroy_stream`` once no work is queued on it.
aclrtStream create_stream(int index);
void destroy_stream(int index, aclrtStream value);
bool stream_query(int index, aclrtStream value);
void stream_synchronize(int index, aclrtStream value);
// Make every later operation on ``value`` wait for ``event``; the call itself
// does not wait.
void stream_wait_event(int index, aclrtStream value, uint64_t event);
aclrtStream stream(int index);

// Block until all work issued to the device has finished.
void synchronize(int index);

// ACLGraph capture tracking (fast-path zero-overhead when no capture is active).
bool is_any_stream_capturing() noexcept;
bool is_stream_capturing(int index, aclrtStream value);
bool is_current_stream_capturing(int index);
void notify_capture_begin(int index, aclrtStream value) noexcept;
void notify_capture_end(int index, aclrtStream value) noexcept;

// Temporarily relaxes the calling thread's ACLGraph capture mode (e.g. around
// driver memory allocation into a graph-private MemPool).  Zero-cost no-op
// when no stream capture is active in the process.
class RelaxedCaptureGuard {
public:
    RelaxedCaptureGuard();
    ~RelaxedCaptureGuard();
    RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
    RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;

private:
    bool active_ = false;
    aclmdlRICaptureMode prev_mode_ = ACL_MODEL_RI_CAPTURE_MODE_GLOBAL;
};

// Synchronization gate for an in-flight async cross-device P2P DMA so
// CachingAllocator retains source/destination storage until the DMA lands.
struct DeferredReady {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> submitted{false};
    std::atomic<uint64_t> event{0};

    bool is_complete() const noexcept;
    void wait_submitted();
    void wait_complete();
    ~DeferredReady();
};

// Direct peer-to-peer (HCCS on Ascend A3) queries and cross-device copies.
bool can_access_peer(int device, int peer_device);
bool enable_peer_access(int device, int peer_device);
void copy_between_devices(void* dst, int dst_index, const void* src, int src_index,
                          size_t nbytes, bool non_blocking = false,
                          void* dst_base = nullptr, const void* src_base = nullptr);

// Zero-overhead fast check and per-tensor/per-device async P2P ordering hooks.
bool has_pending_p2p() noexcept;
void await_pending_p2p_for_ptr(int dst_index, const void* dst_base, aclrtStream dst_stream);
void await_pending_p2p_on_device(int dst_index, aclrtStream dst_stream);
void wait_all_p2p_to_device(int dst_index);

// Byte copies between the host and a device, ordered on the device's stream;
// they return once the bytes have landed.
void copy_to_device(void* device_dst, const void* host_src, size_t nbytes, int index);
void copy_to_host(void* host_dst, const void* device_src, size_t nbytes, int index);
// The same copies, only enqueued on the current stream.  Only pinned host
// memory may be used: the caller must keep it alive until the stream drains.
void copy_to_device_async(void* device_dst, const void* host_src, size_t nbytes, int index);
void copy_to_host_async(void* host_dst, const void* device_src, size_t nbytes, int index);
void copy_on_device(void* dst, const void* src, size_t nbytes, int index);

// Fill ``nbytes`` of device memory with the repeating byte ``value``.
void memset_on_device(void* dst, int32_t value, size_t nbytes, int index);

// (free, total) bytes of device ``index``.
std::pair<size_t, size_t> memory_info(int index);

// Name of the SoC this build of the runtime is running on, as the vendor
// reports it (for example ``Ascend910_9382``); empty when it cannot be read.
const char* device_name();

// Device events: a timestamp recorded on the stream, for timing intervals.
// The handle is the runtime's own event object; zero means it was not created.
uint64_t event_create(bool blocking = false);
void event_record(uint64_t event, int index);
void event_record_on_stream(uint64_t event, int index, aclrtStream value);
void event_synchronize(uint64_t event);
bool event_query(uint64_t event);
double event_elapsed_ms(uint64_t start, uint64_t end);
void event_destroy(uint64_t event);

} // namespace npu
} // namespace tensorplay
