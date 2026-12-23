// Device-level hooks for the Ascend slot: device count, current device,
// synchronization, byte copies and memory information.

#include <cstring>
#include <exception>
#include <memory>

#include "AscendAllocator.h"
#include "AscendPinnedAllocator.h"
#include "AscendRuntime.h"

#if __has_include("tensorplay/stable/c_api.h")
#include "tensorplay/stable/c_api.h"
#define TP_NPU_USE_STABLE_ABI 1
#else
#include "PrivateUse1Hooks.h"
#define TP_NPU_USE_STABLE_ABI 0
#endif

namespace tensorplay {
namespace npu {

namespace {

#if TP_NPU_USE_STABLE_ABI

int32_t stable_is_available(void*) { return npu::device_count() > 0 ? 1 : 0; }
int64_t stable_device_count(void*) { return npu::device_count(); }
int64_t stable_current_device(void*) { return npu::current_device(); }

TP_Status stable_set_device(void*, int64_t index) {
    try {
        npu::set_device(static_cast<int>(index));
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in npu::set_device");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_synchronize(void*, int64_t index) {
    try {
        npu::synchronize(index < 0 ? npu::current_device() : static_cast<int>(index));
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in npu::synchronize");
        return TP_ERR_UNKNOWN;
    }
}

int stable_index_of(TP_Device dev) {
    return dev.index < 0 ? npu::current_device() : static_cast<int>(dev.index);
}

TP_Status stable_copy_bytes(void*, void* dst, TP_Device dst_device, const void* src,
                            TP_Device src_device, size_t nbytes) {
    try {
        const bool dst_npu = dst_device.type == TP_DEVICE_PRIVATEUSE1;
        const bool src_npu = src_device.type == TP_DEVICE_PRIVATEUSE1;
        if (dst_npu && src_npu) {
            const int dst_index = stable_index_of(dst_device);
            const int src_index = stable_index_of(src_device);
            if (dst_index == src_index) {
                copy_on_device(dst, src, nbytes, dst_index);
                return TP_OK;
            }
            std::unique_ptr<char[]> bounce(new char[nbytes]);
            copy_to_host(bounce.get(), src, nbytes, src_index);
            copy_to_device(dst, bounce.get(), nbytes, dst_index);
        } else if (dst_npu) {
            copy_to_device(dst, src, nbytes, stable_index_of(dst_device));
        } else if (src_npu) {
            copy_to_host(dst, src, nbytes, stable_index_of(src_device));
        } else if (nbytes > 0) {
            std::memcpy(dst, src, nbytes);
        }
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in npu::copy_bytes");
        return TP_ERR_UNKNOWN;
    }
}

TP_Status stable_memory_info(void*, int64_t index, size_t* out_free, size_t* out_total) {
    try {
        auto info = npu::memory_info(index < 0 ? npu::current_device() : static_cast<int>(index));
        if (out_free) *out_free = info.first;
        if (out_total) *out_total = info.second;
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_RUNTIME, e.what());
        return TP_ERR_RUNTIME;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in npu::memory_info");
        return TP_ERR_UNKNOWN;
    }
}

int32_t stable_is_pinned_ptr(void*, const void* data) {
    return npu::is_pinned_ptr(data) ? 1 : 0;
}

void stable_pinned_deleter(void* ctx) {
    delete static_cast<DataPtr*>(ctx);
}

TP_Status stable_pinned_allocate(void*, size_t nbytes, TP_Device, void** out_ptr, void** out_ctx,
                                 TP_DeleterFn* out_deleter) {
    try {
        Allocator* alloc = npu::pinned_allocator();
        if (!alloc) {
            tp_stable_set_error(TP_ERR_NOT_IMPLEMENTED, "npu pinned allocator unavailable");
            return TP_ERR_NOT_IMPLEMENTED;
        }
        auto* holder = new DataPtr(alloc->allocate(nbytes));
        *out_ptr = holder->get();
        *out_ctx = holder;
        *out_deleter = &stable_pinned_deleter;
        return TP_OK;
    } catch (const std::exception& e) {
        tp_stable_set_error(TP_ERR_OUT_OF_MEMORY, e.what());
        return TP_ERR_OUT_OF_MEMORY;
    } catch (...) {
        tp_stable_set_error(TP_ERR_UNKNOWN, "unknown error in npu::pinned_allocate");
        return TP_ERR_UNKNOWN;
    }
}

void stable_record_stream(void*, int64_t index, void* data) {
    const int device = index < 0 ? npu::current_device() : static_cast<int>(index);
    npu::record_stream(device, data);
}

const TP_AllocatorVTable g_pinned_allocator_vtable = {
    sizeof(TP_AllocatorVTable),
    nullptr,
    &stable_pinned_allocate,
};

const TP_DeviceHooksVTable g_stable_hooks = {
    sizeof(TP_DeviceHooksVTable),
    nullptr,
    &stable_is_available,
    &stable_device_count,
    &stable_current_device,
    &stable_set_device,
    &stable_synchronize,
    &stable_copy_bytes,
    &stable_memory_info,
    &stable_is_pinned_ptr,
    &g_pinned_allocator_vtable,
    &stable_record_stream,
};

struct AscendStableHooksRegistrar {
    AscendStableHooksRegistrar() {
        (void)tp_stable_register_privateuse1_hooks(&g_stable_hooks);
    }
};

AscendStableHooksRegistrar g_hooks_registrar;

#else

struct AscendHooks final : PrivateUse1HooksInterface {
    bool is_available() const override { return device_count() > 0; }
    int64_t device_count() const override { return npu::device_count(); }
    int64_t current_device() const override { return npu::current_device(); }
    void set_device(int64_t index) const override { npu::set_device(static_cast<int>(index)); }
    void synchronize(int64_t index) const override {
        npu::synchronize(index < 0 ? npu::current_device() : static_cast<int>(index));
    }

    void copy_bytes(void* dst, const Device& dst_device, const void* src,
                    const Device& src_device, size_t nbytes) const override {
        const bool dst_npu = dst_device.is_privateuse1();
        const bool src_npu = src_device.is_privateuse1();
        if (dst_npu && src_npu) {
            const int dst_index = index_of(dst_device);
            const int src_index = index_of(src_device);
            if (dst_index == src_index) {
                copy_on_device(dst, src, nbytes, dst_index);
                return;
            }
            // Between two cards: through the host.
            std::unique_ptr<char[]> bounce(new char[nbytes]);
            copy_to_host(bounce.get(), src, nbytes, src_index);
            copy_to_device(dst, bounce.get(), nbytes, dst_index);
        } else if (dst_npu) {
            copy_to_device(dst, src, nbytes, index_of(dst_device));
        } else if (src_npu) {
            copy_to_host(dst, src, nbytes, index_of(src_device));
        } else {
            std::memcpy(dst, src, nbytes);
        }
    }

    std::pair<size_t, size_t> memory_info(int64_t index) const override {
        return npu::memory_info(index < 0 ? npu::current_device() : static_cast<int>(index));
    }

    bool is_pinned_ptr(const void* data) const override { return npu::is_pinned_ptr(data); }

    // Host memory that a transfer can use asynchronously.  Declared without
    // ``override`` so the file also builds against a core whose hook
    // interface predates these two methods.
    Allocator* pinned_allocator() const { return npu::pinned_allocator(); }

    void record_stream(int64_t index, void* data) const {
        const int device = index < 0 ? npu::current_device() : static_cast<int>(index);
        npu::record_stream(device, data);
    }
};

AscendHooks g_hooks;
REGISTER_PRIVATEUSE1_HOOKS(&g_hooks);

#endif

} // namespace

} // namespace npu
} // namespace tensorplay
