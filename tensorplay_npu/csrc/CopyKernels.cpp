// Allocation, copies, casts and fills: the kernels every other kernel of the
// backend (and the host fallback) is built on.

#include <cstring>
#include <optional>
#include <utility>

#include "AscendAllocator.h"
#include "AscendOpApi.h"
#include "AscendPinnedAllocator.h"
#include "AscendRuntime.h"
#include "AscendTensor.h"
#include "Context.h"
#include "Dispatcher.h"
#include "LocalDispatchKeySet.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

int64_t numel_of(const std::vector<int64_t>& sizes) {
    int64_t n = 1;
    for (int64_t d : sizes) {
        TP_CHECK(d >= 0, "NPU: negative dimension ", d, " in a requested size");
        n *= d;
    }
    return n;
}

Tensor host_tensor(const std::vector<int64_t>& sizes, DType dtype) {
    return Tensor(Storage(static_cast<size_t>(numel_of(sizes)) * elementSize(dtype)), sizes,
                  dtype);
}

Tensor to_host_dense(const Tensor& src) {
    const Tensor dense = contiguous_on_device(src);
    Tensor host = host_tensor(dense.sizes().vec(), dense.dtype());
    copy_to_host(bytes_of(host), bytes_of(dense),
                 static_cast<size_t>(dense.numel()) * elementSize(dense.dtype()),
                 index_of(dense.device()));
    return host;
}

void host_to_device(Tensor& self, const Tensor& src, bool non_blocking) {
    // Shape and dtype are settled on the host, so only dense bytes move.
    Tensor host = src;
    if (host.sizes().vec() != self.sizes().vec()) host = host.expand(self.sizes().vec());
    if (host.dtype() != self.dtype()) host = host.to(self.dtype());
    host = host.contiguous();
    const size_t nbytes = static_cast<size_t>(self.numel()) * elementSize(self.dtype());
    const int index = index_of(self.device());
    // Only pinned host memory can stay alive safely after the call returns.
    const bool async = non_blocking && host.is_pinned();
    if (self.is_contiguous()) {
        if (async) {
            copy_to_device_async(bytes_of(self), bytes_of(host), nbytes, index);
            record_pinned_stream(index, const_cast<void*>(host.impl()->storage().data()));
        } else {
            copy_to_device(bytes_of(self), bytes_of(host), nbytes, index);
        }
        return;
    }
    Tensor staging = empty_on(self.sizes().vec(), self.dtype(), index);
    if (async) {
        copy_to_device_async(bytes_of(staging), bytes_of(host), nbytes, index);
        record_pinned_stream(index, const_cast<void*>(host.impl()->storage().data()));
    } else {
        copy_to_device(bytes_of(staging), bytes_of(host), nbytes, index);
    }
    strided_copy(self, staging);
}

void device_to_host(Tensor& self, const Tensor& src, bool non_blocking) {
    const int index = index_of(src.device());
    if (self.is_contiguous() && src.is_contiguous() && self.dtype() == src.dtype() &&
        self.sizes().vec() == src.sizes().vec()) {
        const size_t nbytes = static_cast<size_t>(self.numel()) * elementSize(self.dtype());
        if (non_blocking && self.is_pinned()) {
            copy_to_host_async(bytes_of(self), bytes_of(src), nbytes, index);
            record_pinned_stream(index, const_cast<void*>(self.impl()->storage().data()));
        } else {
            copy_to_host(bytes_of(self), bytes_of(src), nbytes, index);
        }
        return;
    }
    host_copy_into(self, to_host_dense(src));
}

void device_to_device(Tensor& self, const Tensor& src, bool non_blocking) {
    const int dst_index = index_of(self.device());
    const int src_index = index_of(src.device());
    if (src_index != dst_index) {
        // Direct cross-device P2P DMA (HCCS on Ascend A3) without CPU bounce.
        Tensor source = src;
        if (source.sizes().vec() != self.sizes().vec()) {
            source = source.expand(self.sizes().vec());
        }
        if (source.dtype() != self.dtype()) {
            source = cast_on_device(source, self.dtype());
        }
        if (!source.is_contiguous()) {
            source = contiguous_on_device(source);
        }
        const size_t nbytes = static_cast<size_t>(self.numel()) * elementSize(self.dtype());
        if (self.is_contiguous()) {
            copy_between_devices(bytes_of(self), dst_index, bytes_of(source), src_index, nbytes,
                                 non_blocking, const_cast<void*>(self.impl()->storage().data()),
                                 source.impl()->storage().data());
            return;
        }
        Tensor staging = empty_on(self.sizes().vec(), self.dtype(), dst_index);
        copy_between_devices(bytes_of(staging), dst_index, bytes_of(source), src_index, nbytes,
                             non_blocking, const_cast<void*>(staging.impl()->storage().data()),
                             source.impl()->storage().data());
        strided_copy(self, staging);
        return;
    }
    Tensor source = src;
    if (source.sizes().vec() != self.sizes().vec()) source = source.expand(self.sizes().vec());
    if (source.dtype() == self.dtype()) {
        // On Ascend A3/910C, AI Core vector copy (aclnnInplaceCopy) reaches
        // ~1 TB/s HBM bandwidth (~2x faster than SDMA aclrtMemcpyAsync) for
        // large contiguous buffers, while SDMA stays faster for small buffers.
        constexpr size_t kAiCoreCopyThreshold = size_t(1) << 20;  // 1 MiB
        const size_t nbytes = static_cast<size_t>(self.numel()) * elementSize(self.dtype());
        if (nbytes >= kAiCoreCopyThreshold && self.is_contiguous() && source.is_contiguous()) {
            static const OpApi copy_api("aclnnInplaceCopy");
            aclDataType dt = ACL_DT_UNDEFINED;
            if (copy_api.valid() && acl_dtype_of(self.dtype(), &dt)) {
                Tensor dst_v =
                    self.dim() > kMaxAclDims
                        ? Tensor(self.impl()->storage(), {self.numel()}, {1}, self.dtype(),
                                 self.impl()->storage_offset())
                        : self;
                Tensor src_v =
                    source.dim() > kMaxAclDims
                        ? Tensor(source.impl()->storage(), {source.numel()}, {1}, source.dtype(),
                                 source.impl()->storage_offset())
                        : source;
                try {
                    AclArgs args;
                    const AclTensorRef dst_ref = args.tensor(dst_v);
                    const AclTensorRef src_ref = args.tensor(src_v);
                    copy_api.run(dst_index, dst_ref, src_ref);
                    return;
                } catch (...) {
                    // Fall through to async D2D memcpy for dtypes aclnnInplaceCopy declines.
                }
            }
        }
        strided_copy(self, source);
        return;
    }
    // The operator library converts the values on the device.  A dense
    // destination takes the result directly; anything else receives it
    // through the ordinary strided copy.
    if (!source.is_contiguous()) source = contiguous_on_device(source);
    if (self.is_contiguous() && self.impl()->storage_offset() == 0) {
        cast_into(self, source);
        return;
    }
    strided_copy(self, cast_on_device(source, self.dtype()));
}

} // namespace

DType infer_full_dtype(const Scalar& fill_value) {
    if (fill_value.isBoolean()) return DType::Bool;
    if (fill_value.isIntegral(false)) return DType::Int64;
    if (fill_value.isComplex()) {
        return globalContext().defaultDType() == DType::Float64 ? DType::ComplexDouble
                                                                : DType::ComplexFloat;
    }
    return globalContext().defaultDType();
}

Tensor empty_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                    std::optional<Device> device, bool pin_memory) {
    TP_CHECK(!pin_memory, "NPU tensors cannot be pinned host memory");
    numel_of(size);
    const int index = device ? index_of(*device) : current_device();
    const DType resolved = (!dtype.has_value() || *dtype == DType::Undefined)
                               ? globalContext().defaultDType()
                               : *dtype;
    return empty_on(size, resolved, index);
}

Tensor empty_memory_format_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                                  std::optional<int64_t> layout, std::optional<Device> device,
                                  std::optional<bool> pin_memory,
                                  std::optional<int64_t> memory_format) {
    (void)layout;
    (void)memory_format;
    return empty_kernel(size, dtype, device, pin_memory.value_or(false));
}

Tensor& copy_kernel(Tensor& self, const Tensor& src, bool non_blocking) {
    if (self.numel() == 0) return self;
    const bool self_npu = self.device().is_privateuse1();
    const bool src_npu = src.device().is_privateuse1();
    TP_CHECK((self_npu || self.device().is_cpu()) && (src_npu || src.device().is_cpu()),
             "NPU copies run between NPU devices and the host, not ", src.device().toString(),
             " -> ", self.device().toString());
    if (self_npu && src_npu) {
        device_to_device(self, src, non_blocking);
    } else if (self_npu) {
        host_to_device(self, src, non_blocking);
    } else {
        device_to_host(self, src, non_blocking);
    }
    return self;
}

Tensor& fill_kernel(Tensor& self, const Scalar& value) {
    if (self.numel() == 0) return self;
    const int index = index_of(self.device());
    const bool is_zero = (value.isIntegral(true) && value.to<int64_t>() == 0) ||
                         (value.isFloatingPoint() && value.toDouble() == 0.0);
    if (self.is_contiguous() && self.device().is_privateuse1()) {
        // Collapse rank > kMaxAclDims contiguous tensors to 1-D views so
        // high-rank allocations (e.g. rank-9 diagonal backward) stay on device.
        Tensor flat =
            self.dim() > kMaxAclDims
                ? Tensor(self.impl()->storage(), {self.numel()}, {1}, self.dtype(),
                         self.impl()->storage_offset())
                : self;
        const bool is_fp8 =
            self.dtype() == DType::Float8_e5m2 || self.dtype() == DType::Float8_e4m3fn;
        if (is_zero) {
            // Fast AI Core zeroing for standard dtypes; async runtime memset for
            // FP8 or any dtype aclnnInplaceZero declines (rank- & dtype-agnostic).
            static const OpApi zero_api("aclnnInplaceZero");
            if (!is_fp8 && zero_api.valid()) {
                try {
                    AclArgs args;
                    const AclTensorRef selfr = args.tensor(flat);
                    zero_api.run(index, selfr);
                    return self;
                } catch (...) {
                    // Fall through to async device memset below.
                }
            }
            memset_on_device(bytes_of(self), 0,
                             static_cast<size_t>(self.numel()) * elementSize(self.dtype()), index);
            return self;
        }
        static const OpApi fill_api("aclnnInplaceFillScalar");
        if (!is_fp8 && fill_api.valid()) {
            try {
                AclArgs args;
                const AclTensorRef selfr = args.tensor(flat);
                fill_api.run(index, selfr, args.scalar(value, self.dtype()));
                return self;
            } catch (...) {
                // A type the operator refuses keeps the host staging below.
            }
        }
    }
    Tensor host = host_tensor(self.sizes().vec(), self.dtype());
    {
        impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys());
        DispatchStub<Tensor&, Tensor&, const Scalar&>::call("fill_.Scalar", DispatchKey::CPU,
                                                            host, value);
    }
    host_to_device(self, host, false);
    return self;
}

Tensor& zero_kernel(Tensor& self) { return fill_kernel(self, Scalar(int64_t(0))); }

Tensor clone_kernel(const Tensor& self, std::optional<int64_t> memory_format) {
    (void)memory_format;
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index_of(self.device()));
    if (out.numel() > 0) strided_copy(out, self);
    return out;
}

Tensor contiguous_kernel(const Tensor& self, int64_t memory_format) {
    (void)memory_format;
    if (self.is_contiguous()) return self;
    return clone_kernel(self, std::nullopt);
}

Tensor empty_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    const DType type = dtype == DType::Undefined ? self.dtype() : dtype;
    if (device && !device->is_privateuse1()) {
        return Tensor(self.sizes().vec(), type, *device);
    }
    const int index = device ? index_of(*device) : index_of(self.device());
    return empty_on(self.sizes().vec(), type, index);
}

Scalar item_kernel(const Tensor& self) {
    TP_CHECK(self.numel() == 1, "item() only supported for 1-element tensors");
    return to_host_dense(self).item();
}

// -- constant-filled allocation ----------------------------------------------
//
// ``zeros``/``ones``/``full`` are an allocation plus one fill launch, so a
// constant tensor never crosses the host link.

Tensor zeros_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                    std::optional<Device> device, bool pin_memory) {
    Tensor out = empty_kernel(size, dtype, device, pin_memory);
    if (out.numel() > 0) fill_kernel(out, Scalar(int64_t(0)));
    return out;
}

Tensor ones_kernel(const std::vector<int64_t>& size, std::optional<DType> dtype,
                   std::optional<Device> device, bool pin_memory) {
    Tensor out = empty_kernel(size, dtype, device, pin_memory);
    if (out.numel() > 0) fill_kernel(out, Scalar(int64_t(1)));
    return out;
}

Tensor full_kernel(const std::vector<int64_t>& size, const Scalar& fill_value, DType dtype,
                   std::optional<Device> device, bool pin_memory) {
    const DType resolved = dtype == DType::Undefined ? infer_full_dtype(fill_value) : dtype;
    Tensor out = empty_kernel(size, resolved, device, pin_memory);
    if (out.numel() > 0) fill_kernel(out, fill_value);
    return out;
}

Tensor zeros_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    Tensor out = empty_like_kernel(self, dtype, device);
    if (out.numel() > 0) fill_kernel(out, Scalar(int64_t(0)));
    return out;
}

Tensor ones_like_kernel(const Tensor& self, DType dtype, std::optional<Device> device) {
    Tensor out = empty_like_kernel(self, dtype, device);
    if (out.numel() > 0) fill_kernel(out, Scalar(int64_t(1)));
    return out;
}

Tensor full_like_kernel(const Tensor& self, const Scalar& fill_value, DType dtype,
                        std::optional<Device> device) {
    Tensor out = empty_like_kernel(self, dtype, device);
    if (out.numel() > 0) fill_kernel(out, fill_value);
    return out;
}


namespace sig = kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUCopyKernels) {
    m.impl("empty_like", static_cast<sig::empty_like*>(&empty_like_kernel));
    m.impl("item", static_cast<sig::item*>(&item_kernel));
    m.impl("_local_scalar_dense", static_cast<sig::_local_scalar_dense*>(&item_kernel));
    m.impl("empty", static_cast<sig::empty*>(&empty_kernel));
    m.impl("zeros", static_cast<sig::zeros*>(&zeros_kernel));
    m.impl("ones", static_cast<sig::ones*>(&ones_kernel));
    m.impl("full", static_cast<sig::full*>(&full_kernel));
    m.impl("zeros_like", static_cast<sig::zeros_like*>(&zeros_like_kernel));
    m.impl("ones_like", static_cast<sig::ones_like*>(&ones_like_kernel));
    m.impl("full_like", static_cast<sig::full_like*>(&full_like_kernel));
    m.impl("empty.memory_format",
           static_cast<sig::empty__memory_format*>(&empty_memory_format_kernel));
    m.impl("copy_", static_cast<sig::copy_*>(&copy_kernel));
    m.impl("fill_.Scalar", static_cast<sig::fill___Scalar*>(&fill_kernel));
    m.impl("zero_", static_cast<sig::zero_*>(&zero_kernel));
    m.impl("clone", static_cast<sig::clone*>(&clone_kernel));
    m.impl("contiguous", static_cast<sig::contiguous*>(&contiguous_kernel));
}

} // namespace npu
} // namespace tensorplay
