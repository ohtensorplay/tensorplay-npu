#pragma once

// Ascend runtime glue: error checking, the per-device stream every kernel of
// this backend is ordered on, the thread's current device, and a guard that
// makes a device current for the length of a call.

#include <cstddef>
#include <cstdint>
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
                 aclGetRecentErrMsg(), " (", #expr, ")");                      \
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
// reports it (for example ``Ascend910B4``); empty when it cannot be read.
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
