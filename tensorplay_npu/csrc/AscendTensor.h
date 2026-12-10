#pragma once

// Tensor helpers shared by the kernels of this backend: device allocation,
// strided copies and the host staging a layout change falls back to.

#include <cstdint>
#include <vector>

#include "AscendAllocator.h"
#include "AscendRuntime.h"
#include "Tensor.h"

namespace tensorplay {
namespace npu {

// The address of the first element of ``t``, read straight from its storage.
// ``Tensor::data_ptr()`` walks the core's device-pointer path, which costs an
// order of magnitude more per call than the storage lookup; the arithmetic is
// the same one that accessor performs (storage base plus element offset).
inline void* bytes_of(const Tensor& t) {
    const Storage& storage = t.impl()->storage();
    return static_cast<char*>(const_cast<void*>(storage.data())) +
           static_cast<int64_t>(t.impl()->storage_offset()) *
               static_cast<int64_t>(t.itemsize());
}

// Allocate an uninitialised contiguous tensor on device ``index``.
Tensor empty_on(const std::vector<int64_t>& sizes, DType dtype, int index);

// ``t`` itself when contiguous, otherwise a contiguous copy on its device.
Tensor contiguous_on_device(const Tensor& t);

// A view whose elements run backwards through memory cannot be handed to
// the operator library as a descriptor; operands like that take the host.
inline bool has_negative_stride(const Tensor& t) {
    const IntArrayRef strides = t.stride();
    for (int64_t stride : strides) {
        if (stride < 0) return true;
    }
    return false;
}

// A broadcast view repeats elements through a zero stride, which the device
// copy cannot express as a one-to-one descriptor.
inline bool has_zero_stride(const Tensor& t) {
    const IntArrayRef sizes = t.sizes();
    const IntArrayRef strides = t.stride();
    for (size_t i = 0; i < strides.size(); ++i) {
        if (strides[i] == 0 && sizes[i] > 1) return true;
    }
    return false;
}

// Copy ``src`` into ``dst`` on one device (same dtype, same shape; either
// may be strided).
void strided_copy(const Tensor& dst, const Tensor& src);

// Run the host copy kernel: the call that reaches this helper has already
// passed autograd.
void host_copy_into(Tensor& dst, const Tensor& src);

} // namespace npu
} // namespace tensorplay
