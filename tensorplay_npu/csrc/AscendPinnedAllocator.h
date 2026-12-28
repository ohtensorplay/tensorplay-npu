#pragma once

#include <cstdint>

#include "Allocator.h"

namespace tensorplay {
namespace npu {

// Allocator for host memory pinned for transfers to the device.  A block is
// backed by ``aclrtMallocHost``, so a copy from or into it can be genuinely
// asynchronous; released blocks stay cached until the streams that copied
// through them have drained.
Allocator* pinned_allocator();

// Whether ``data`` is the base of a live pinned block.
bool is_pinned_ptr(const void* data);

// Record that the pinned block based at ``base`` is used by the current
// stream of ``index``, so its release waits for that stream.
void record_pinned_stream(int index, void* base);

// Return every cached, unused pinned block to the runtime.
void empty_pinned_cache();

// Notify the pinned allocator that ``stream`` on ``index`` has been
// synchronized and is about to be destroyed.
void on_pinned_stream_destroyed(int index, void* stream);

} // namespace npu
} // namespace tensorplay