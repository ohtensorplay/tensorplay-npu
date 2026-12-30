#include "AscendOpApi.h"

#include <dlfcn.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include "AscendTensor.h"
#include "TypePromotion.h"

namespace tensorplay {
namespace npu {

namespace {

void* open_library(const char* name) {
    if (void* handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL)) return handle;
    const char* roots[] = {
        std::getenv("ASCEND_TOOLKIT_HOME"),
        std::getenv("ASCEND_HOME_PATH"),
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
    };
    for (const char* root : roots) {
        if (root == nullptr || root[0] == '\0') continue;
        const std::string path = std::string(root) + "/lib64/" + name;
        if (void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL)) return handle;
    }
    return nullptr;
}

struct SymbolTable {
    std::mutex lock;
    std::unordered_map<std::string, void*> resolved;
    std::vector<void*> libraries;
};

SymbolTable& symbol_table() {
    static SymbolTable table;
    return table;
}

void load_custom_op_libraries(const char* paths, SymbolTable& table) {
    for (const char* p = paths; *p != '\0';) {
        while (*p == ':') ++p;
        const char* start = p;
        while (*p != '\0' && *p != ':') ++p;
        if (p == start) break;
        const std::string path(start, p);
        void* handle = path.find('/') != std::string::npos
                           ? dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL)
                           : open_library(path.c_str());
        TP_CHECK(handle != nullptr, "cannot load the custom operator library ", path,
                 ": ", dlerror());
        table.resolved.clear();
        table.libraries.push_back(handle);
    }
}

void load_env_custom_op_libraries(SymbolTable& table) {
    static std::once_flag once;
    std::call_once(once, [&table] {
        if (const char* env = std::getenv("TENSORPLAY_NPU_CUSTOM_OPS"))
            load_custom_op_libraries(env, table);
    });
}

} // namespace

void load_custom_op_libraries(const char* paths) {
    TP_CHECK(paths != nullptr, "no custom operator library paths given");
    SymbolTable& table = symbol_table();
    std::lock_guard<std::mutex> guard(table.lock);
    load_custom_op_libraries(paths, table);
}

void* op_api_symbol(const char* name) {
    SymbolTable& table = symbol_table();
    std::lock_guard<std::mutex> guard(table.lock);
    if (const auto it = table.resolved.find(name); it != table.resolved.end()) return it->second;
    if (table.libraries.empty()) {
        for (const char* library : {"libopapi.so", "libopapi_math.so", "libopapi_nn.so",
                                    "libopapi_cv.so", "libopapi_transformer.so"}) {
            if (void* handle = open_library(library)) table.libraries.push_back(handle);
        }
    }
    load_env_custom_op_libraries(table);
    void* address = nullptr;
    for (void* handle : table.libraries) {
        address = dlsym(handle, name);
        if (address != nullptr) break;
    }
    table.resolved.emplace(name, address);
    return address;
}

namespace detail {

// Pooled, inline-storage descriptor container: common ops (<= 8 tensors,
// <= 4 scalars, <= 4 int arrays, <= 16 total ints) perform ZERO heap allocs.
struct AclArgsImpl {
    static constexpr uint8_t kInlineTensors = 8;
    static constexpr uint8_t kInlineScalars = 4;
    static constexpr uint8_t kInlineArrays = 4;
    static constexpr uint8_t kInlineBoolArrays = 2;
    static constexpr uint8_t kInlineIntVals = 16;
    static constexpr uint8_t kInlineBoolVals = 8;

    std::atomic<uint32_t> refcount{1};
    AclArgsImpl* next_free = nullptr;

    aclTensor* inline_tensors[kInlineTensors] = {};
    aclScalar* inline_scalars[kInlineScalars] = {};
    aclIntArray* inline_arrays[kInlineArrays] = {};
    aclBoolArray* inline_bool_arrays[kInlineBoolArrays] = {};
    int64_t inline_int_vals[kInlineIntVals] = {};
    bool inline_bool_vals[kInlineBoolVals] = {};

    uint8_t num_tensors = 0;
    uint8_t num_scalars = 0;
    uint8_t num_arrays = 0;
    uint8_t num_bool_arrays = 0;
    uint8_t num_int_vals = 0;
    uint8_t num_bool_vals = 0;

    // Rare overflow containers (untouched on 99.9% of ops).
    std::vector<aclTensor*> extra_tensors;
    std::vector<aclScalar*> extra_scalars;
    std::vector<aclIntArray*> extra_arrays;
    std::vector<aclBoolArray*> extra_bool_arrays;
    std::vector<aclTensorList*> tensor_lists;
    std::vector<aclScalarList*> scalar_lists;
    std::vector<std::unique_ptr<bool[]>> extra_bool_storage;
    std::vector<std::unique_ptr<int64_t[]>> extra_int_storage;
    std::vector<std::unique_ptr<std::vector<AclTensorRef>>> list_storage;
    std::vector<std::unique_ptr<std::vector<AclScalarRef>>> scalar_list_storage;

    void push_tensor(aclTensor* t) {
        if (num_tensors < kInlineTensors) {
            inline_tensors[num_tensors++] = t;
        } else {
            extra_tensors.push_back(t);
        }
    }

    void push_scalar(aclScalar* s) {
        if (num_scalars < kInlineScalars) {
            inline_scalars[num_scalars++] = s;
        } else {
            extra_scalars.push_back(s);
        }
    }

    void push_int_array(aclIntArray* a) {
        if (num_arrays < kInlineArrays) {
            inline_arrays[num_arrays++] = a;
        } else {
            extra_arrays.push_back(a);
        }
    }

    void push_bool_array(aclBoolArray* a) {
        if (num_bool_arrays < kInlineBoolArrays) {
            inline_bool_arrays[num_bool_arrays++] = a;
        } else {
            extra_bool_arrays.push_back(a);
        }
    }

    int64_t* alloc_ints(size_t count) {
        if (count <= static_cast<size_t>(kInlineIntVals - num_int_vals)) {
            int64_t* out = inline_int_vals + num_int_vals;
            num_int_vals = static_cast<uint8_t>(num_int_vals + count);
            return out;
        }
        extra_int_storage.push_back(std::unique_ptr<int64_t[]>(new int64_t[count + 1]));
        return extra_int_storage.back().get();
    }

    bool* alloc_bools(size_t count) {
        if (count <= static_cast<size_t>(kInlineBoolVals - num_bool_vals)) {
            bool* out = inline_bool_vals + num_bool_vals;
            num_bool_vals = static_cast<uint8_t>(num_bool_vals + count);
            return out;
        }
        extra_bool_storage.push_back(std::unique_ptr<bool[]>(new bool[count + 1]));
        return extra_bool_storage.back().get();
    }

    void destroy_descriptors() noexcept {
        for (uint8_t i = 0; i < num_tensors; ++i) aclDestroyTensor(inline_tensors[i]);
        num_tensors = 0;
        for (uint8_t i = 0; i < num_scalars; ++i) aclDestroyScalar(inline_scalars[i]);
        num_scalars = 0;
        for (uint8_t i = 0; i < num_arrays; ++i) aclDestroyIntArray(inline_arrays[i]);
        num_arrays = 0;
        for (uint8_t i = 0; i < num_bool_arrays; ++i) aclDestroyBoolArray(inline_bool_arrays[i]);
        num_bool_arrays = 0;
        num_int_vals = 0;
        num_bool_vals = 0;

        if (!extra_tensors.empty()) [[unlikely]] {
            for (aclTensor* t : extra_tensors) aclDestroyTensor(t);
            extra_tensors.clear();
        }
        if (!extra_scalars.empty()) [[unlikely]] {
            for (aclScalar* s : extra_scalars) aclDestroyScalar(s);
            extra_scalars.clear();
        }
        if (!extra_arrays.empty()) [[unlikely]] {
            for (aclIntArray* a : extra_arrays) aclDestroyIntArray(a);
            extra_arrays.clear();
        }
        if (!extra_bool_arrays.empty()) [[unlikely]] {
            for (aclBoolArray* a : extra_bool_arrays) aclDestroyBoolArray(a);
            extra_bool_arrays.clear();
        }
        if (!tensor_lists.empty()) [[unlikely]] {
            for (aclTensorList* l : tensor_lists) aclDestroyTensorList(l);
            tensor_lists.clear();
        }
        if (!scalar_lists.empty()) [[unlikely]] {
            for (aclScalarList* l : scalar_lists) aclDestroyScalarList(l);
            scalar_lists.clear();
        }
        if (!extra_bool_storage.empty()) [[unlikely]] extra_bool_storage.clear();
        if (!extra_int_storage.empty()) [[unlikely]] extra_int_storage.clear();
        if (!list_storage.empty()) [[unlikely]] list_storage.clear();
        if (!scalar_list_storage.empty()) [[unlikely]] scalar_list_storage.clear();
    }

    ~AclArgsImpl() { destroy_descriptors(); }
};

namespace {

// Lock-free/tiny-spinlock intrusive freelist for AclArgsImpl recycling.
struct AclArgsPool {
    static constexpr size_t kMaxPooled = 256;
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    AclArgsImpl* head = nullptr;
    size_t count = 0;

    static AclArgsPool& get() {
        static auto* pool = new AclArgsPool();
        return *pool;
    }

    AclArgsImpl* acquire() {
        while (lock.test_and_set(std::memory_order_acquire)) cpu_pause();
        AclArgsImpl* obj = head;
        if (obj != nullptr) {
            head = obj->next_free;
            obj->next_free = nullptr;
            --count;
        }
        lock.clear(std::memory_order_release);
        if (obj != nullptr) {
            obj->refcount.store(1, std::memory_order_relaxed);
            return obj;
        }
        return new AclArgsImpl();
    }

    void recycle(AclArgsImpl* obj) noexcept {
        obj->destroy_descriptors();
        while (lock.test_and_set(std::memory_order_acquire)) cpu_pause();
        if (count < kMaxPooled) {
            obj->next_free = head;
            head = obj;
            ++count;
            lock.clear(std::memory_order_release);
            return;
        }
        lock.clear(std::memory_order_release);
        delete obj;
    }
};

} // namespace

void retain_acl_args_impl(AclArgsImpl* impl) noexcept {
    if (impl != nullptr) {
        impl->refcount.fetch_add(1, std::memory_order_relaxed);
    }
}

void release_acl_args_impl(AclArgsImpl* impl) noexcept {
    if (impl == nullptr) return;
    if (impl->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        AclArgsPool::get().recycle(impl);
    }
}

const ExecCacheApi& exec_cache_api() {
    static const ExecCacheApi api = [] {
        ExecCacheApi resolved;
        resolved.init = reinterpret_cast<void (*)()>(op_api_symbol("InitPTACacheThreadLocal"));
        resolved.uninit = reinterpret_cast<void (*)()>(op_api_symbol("UnInitPTACacheThreadLocal"));
        resolved.set_key = reinterpret_cast<void (*)(const uint8_t*, size_t)>(
            op_api_symbol("SetPTACacheHashKey"));
        resolved.find = reinterpret_cast<aclOpExecutor* (*)(const uint8_t*, size_t, uint64_t*)>(
            op_api_symbol("PTAFindExecCache"));
        resolved.usable = reinterpret_cast<bool (*)(const char*)>(op_api_symbol("CanUsePTACache"));
        resolved.add_tensor_addr =
            reinterpret_cast<void (*)(void*)>(op_api_symbol("AddTensorAddrToCachedList"));
        return resolved;
    }();
    return api;
}

namespace {

constexpr int kWorkspaceMaxDevices = 64;

struct StreamWorkspace {
    aclrtStream stream = nullptr;
    void* ptr = nullptr;
    size_t size = 0;
};

struct DeviceWorkspaces {
    std::mutex mu;
    std::vector<StreamWorkspace> entries;
    std::atomic<bool> has_any{false};
};

std::array<DeviceWorkspaces, kWorkspaceMaxDevices>& workspace_table() {
    static auto* table = new std::array<DeviceWorkspaces, kWorkspaceMaxDevices>();
    return *table;
}

} // namespace

bool has_op_workspaces(int index) noexcept {
    if (index < 0 || index >= kWorkspaceMaxDevices) return false;
    return workspace_table()[static_cast<size_t>(index)].has_any.load(std::memory_order_acquire);
}

void release_op_workspaces(int index) {
    if (index < 0 || index >= kWorkspaceMaxDevices) return;
    DeviceWorkspaces& dev = workspace_table()[static_cast<size_t>(index)];
    if (!dev.has_any.load(std::memory_order_acquire)) return;
    std::vector<void*> to_free;
    {
        std::lock_guard<std::mutex> lock(dev.mu);
        for (StreamWorkspace& entry : dev.entries) {
            if (entry.ptr != nullptr) {
                to_free.push_back(entry.ptr);
                entry.ptr = nullptr;
                entry.size = 0;
            }
        }
        dev.entries.clear();
        dev.has_any.store(false, std::memory_order_release);
    }
    if (!to_free.empty()) {
        DeviceGuard guard(index);
        for (void* ptr : to_free) {
            (void)aclrtFree(ptr);
        }
    }
}

void release_op_workspace_for_stream(int index, aclrtStream stream) {
    if (index < 0 || index >= kWorkspaceMaxDevices || stream == nullptr) return;
    DeviceWorkspaces& dev = workspace_table()[static_cast<size_t>(index)];
    if (!dev.has_any.load(std::memory_order_acquire)) return;
    void* to_free = nullptr;
    {
        std::lock_guard<std::mutex> lock(dev.mu);
        for (auto it = dev.entries.begin(); it != dev.entries.end(); ++it) {
            if (it->stream == stream) {
                to_free = it->ptr;
                dev.entries.erase(it);
                break;
            }
        }
        bool any = false;
        for (const StreamWorkspace& e : dev.entries) {
            if (e.ptr != nullptr) {
                any = true;
                break;
            }
        }
        dev.has_any.store(any, std::memory_order_release);
    }
    if (to_free != nullptr) {
        DeviceGuard guard(index);
        (void)aclrtFree(to_free);
    }
}

void* workspace_for_fast(int index, aclrtStream stream, uint64_t nbytes) {
    if (index < 0 || index >= kWorkspaceMaxDevices) return nullptr;
    DeviceWorkspaces& dev = workspace_table()[static_cast<size_t>(index)];
    const size_t need = static_cast<size_t>(nbytes);
    std::lock_guard<std::mutex> lock(dev.mu);
    for (const StreamWorkspace& entry : dev.entries) {
        if (entry.stream == stream && entry.size >= need && entry.ptr != nullptr) {
            return entry.ptr;
        }
    }
    return nullptr;
}

void* workspace_for(int index, aclrtStream stream, uint64_t nbytes) {
    TP_CHECK(index >= 0 && index < kWorkspaceMaxDevices, "device index ", index, " out of range");
    DeviceWorkspaces& dev = workspace_table()[static_cast<size_t>(index)];
    const size_t need = static_cast<size_t>(nbytes);

    // Fast path: existing stream scratch is already large enough.
    {
        std::lock_guard<std::mutex> lock(dev.mu);
        for (const StreamWorkspace& entry : dev.entries) {
            if (entry.stream == stream && entry.size >= need && entry.ptr != nullptr) {
                return entry.ptr;
            }
        }
    }

    // Slow path: drain device before freeing/growing so in-flight ops complete
    // and we never hold both the old and new workspace buffers simultaneously.
    synchronize(index);
    void* old_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lock(dev.mu);
        for (StreamWorkspace& entry : dev.entries) {
            if (entry.stream == stream) {
                if (entry.size >= need && entry.ptr != nullptr) return entry.ptr;
                old_ptr = entry.ptr;
                entry.ptr = nullptr;
                entry.size = 0;
                break;
            }
        }
    }
    if (old_ptr != nullptr) {
        DeviceGuard guard(index);
        (void)aclrtFree(old_ptr);
    }

    void* grown = nullptr;
    {
        DeviceGuard guard(index);
        aclError status = aclrtMalloc(&grown, need, ACL_MEM_MALLOC_HUGE_FIRST);
        if (status != ACL_SUCCESS) {
            empty_cache_device(index);
            grown = nullptr;
            status = aclrtMalloc(&grown, need, ACL_MEM_MALLOC_HUGE_FIRST);
            TP_ACL_CHECK(status);
        }
    }

    void* superseded = nullptr;
    void* result = grown;
    {
        std::lock_guard<std::mutex> lock(dev.mu);
        StreamWorkspace* target = nullptr;
        for (StreamWorkspace& entry : dev.entries) {
            if (entry.stream == stream) {
                target = &entry;
                break;
            }
        }
        if (target == nullptr) {
            dev.entries.push_back(StreamWorkspace{stream, grown, need});
        } else if (target->ptr != nullptr && target->size >= need) {
            superseded = grown;
            result = target->ptr;
        } else {
            // Another thread raced with a smaller buffer; keep the larger one
            // after ensuring the smaller buffer is no longer needed.
            if (target->ptr != nullptr) {
                superseded = target->ptr;
            }
            target->ptr = grown;
            target->size = need;
        }
        dev.has_any.store(true, std::memory_order_release);
    }
    if (superseded != nullptr) {
        if (superseded != grown) synchronize(index);
        DeviceGuard guard(index);
        (void)aclrtFree(superseded);
    }
    return result;
}

} // namespace detail

bool acl_dtype_of(DType dtype, aclDataType* data_type) {
    switch (dtype) {
        case DType::Float32: *data_type = ACL_FLOAT; return true;
        case DType::Float16: *data_type = ACL_FLOAT16; return true;
        case DType::BFloat16: *data_type = ACL_BF16; return true;
        case DType::Float64: *data_type = ACL_DOUBLE; return true;
        case DType::Int64: *data_type = ACL_INT64; return true;
        case DType::Int32: *data_type = ACL_INT32; return true;
        case DType::Int16: *data_type = ACL_INT16; return true;
        case DType::Int8: *data_type = ACL_INT8; return true;
        case DType::UInt8: *data_type = ACL_UINT8; return true;
        case DType::QInt8: *data_type = ACL_INT8; return true;
        case DType::QUInt8: *data_type = ACL_UINT8; return true;
        case DType::QInt32: *data_type = ACL_INT32; return true;
        case DType::Bool: *data_type = ACL_BOOL; return true;
        case DType::Float8_e5m2: *data_type = ACL_FLOAT8_E5M2; return true;
        case DType::Float8_e4m3fn: *data_type = ACL_FLOAT8_E4M3FN; return true;
        default: return false;
    }
}

DType binary_result_dtype(const Tensor& a, const Tensor& b) {
    if (a.dtype() == b.dtype()) return a.dtype();
    const bool a_scalar = a.dim() == 0;
    const bool b_scalar = b.dim() == 0;
    if (a_scalar != b_scalar) {
        const Tensor& full = a_scalar ? b : a;
        const Tensor& scalar = a_scalar ? a : b;
        const bool same_kind = isFloatingType(full.dtype()) == isFloatingType(scalar.dtype()) &&
                               (full.dtype() == DType::Bool) == (scalar.dtype() == DType::Bool);
        if (same_kind || (isFloatingType(full.dtype()) && !isFloatingType(scalar.dtype()))) {
            return full.dtype();
        }
    }
    return promoteTypes(a.dtype(), b.dtype());
}

bool is_fp8_dtype(DType dtype) {
    return dtype == DType::Float8_e5m2 || dtype == DType::Float8_e4m3fn;
}

Tensor fp8_to_f32_lut(DType fp8_dt, int index) {
    static std::mutex mu;
    static auto* cache = new std::array<std::array<Tensor, 64>, 2>();
    const size_t slot = fp8_dt == DType::Float8_e5m2 ? 0 : 1;
    std::lock_guard<std::mutex> lock(mu);
    Tensor& entry = (*cache)[slot][static_cast<size_t>(index)];
    if (!entry.defined()) {
        std::vector<float> host(256);
        for (int i = 0; i < 256; ++i) {
            const uint8_t b = static_cast<uint8_t>(i);
            host[static_cast<size_t>(i)] =
                fp8_dt == DType::Float8_e5m2 ? fp8e5m2_to_fp32_value(b)
                                             : fp8e4m3fn_to_fp32_value(b);
        }
        Tensor dev = empty_on({256}, DType::Float32, index);
        copy_to_device(bytes_of(dev), host.data(), host.size() * sizeof(float), index);
        entry = std::move(dev);
    }
    return entry;
}

// Indexed by (static_cast<int32_t>(static_cast<int16_t>(f16_bits)) + 32768).
Tensor f16_to_fp8_lut(DType fp8_dt, int index) {
    static std::mutex mu;
    static auto* cache = new std::array<std::array<Tensor, 64>, 2>();
    const size_t slot = fp8_dt == DType::Float8_e5m2 ? 0 : 1;
    std::lock_guard<std::mutex> lock(mu);
    Tensor& entry = (*cache)[slot][static_cast<size_t>(index)];
    if (!entry.defined()) {
        std::vector<uint8_t> host(65536);
        for (int i = -32768; i <= 32767; ++i) {
            const uint16_t bits = static_cast<uint16_t>(static_cast<int16_t>(i));
            const float val = static_cast<float>(Half(bits, Half::from_bits()));
            host[static_cast<size_t>(i + 32768)] =
                fp8_dt == DType::Float8_e5m2 ? fp8e5m2_from_fp32_value(val)
                                             : fp8e4m3fn_from_fp32_value(val);
        }
        Tensor dev = empty_on({65536}, DType::UInt8, index);
        copy_to_device(bytes_of(dev), host.data(), host.size(), index);
        entry = std::move(dev);
    }
    return entry;
}

Tensor cast_fp8_on_device(const Tensor& t, DType dst_dtype) {
    static const OpApi select_api("aclnnIndexSelect");
    static const OpApi adds_api("aclnnAdds");
    const int index = index_of(t.device());
    const std::vector<int64_t> orig_sizes = t.sizes().vec();
    const int64_t n = t.numel();
    if (n == 0) return empty_on(orig_sizes, dst_dtype, index);

    if (is_fp8_dtype(t.dtype())) {
        Tensor dense_src = t.is_contiguous() ? t : contiguous_on_device(t);
        Tensor u8_1d(dense_src.impl()->storage(), {n}, {1}, DType::UInt8,
                     dense_src.impl()->storage_offset());
        Tensor idx_i32 = cast_on_device(u8_1d, DType::Int32);
        Tensor lut = fp8_to_f32_lut(t.dtype(), index);
        Tensor f32_1d = empty_on({n}, DType::Float32, index);
        {
            AclArgs args;
            select_api.run(index, args.tensor(lut), int64_t{0}, args.tensor(idx_i32),
                           args.tensor(f32_1d));
        }
        Tensor f32(f32_1d.impl()->storage(), orig_sizes, DType::Float32);
        return dst_dtype == DType::Float32 ? f32 : cast_on_device(f32, dst_dtype);
    }

    // Non-FP8 -> FP8 via Float16 + 64 KiB on-device LUT.
    Tensor f16 = t.dtype() == DType::Float16 ? t : cast_on_device(t, DType::Float16);
    Tensor dense_f16 = f16.is_contiguous() ? f16 : contiguous_on_device(f16);
    Tensor i16_1d(dense_f16.impl()->storage(), {n}, {1}, DType::Int16,
                  dense_f16.impl()->storage_offset());
    Tensor i32_1d = cast_on_device(i16_1d, DType::Int32);
    Tensor idx_1d = empty_on({n}, DType::Int32, index);
    {
        AclArgs args;
        adds_api.run(index, args.tensor(i32_1d), args.scalar(Scalar(int64_t{32768}), DType::Int32),
                     args.scalar(Scalar(int64_t{1}), DType::Int32), args.tensor(idx_1d));
    }
    Tensor lut = f16_to_fp8_lut(dst_dtype, index);
    Tensor u8_out = empty_on({n}, DType::UInt8, index);
    {
        AclArgs args;
        select_api.run(index, args.tensor(lut), int64_t{0}, args.tensor(idx_1d),
                       args.tensor(u8_out));
    }
    return Tensor(u8_out.impl()->storage(), orig_sizes, dst_dtype);
}

bool is_complex_dtype(DType dt) {
    return dt == DType::ComplexFloat || dt == DType::ComplexDouble;
}

DType complex_component_dtype(DType dt) {
    return dt == DType::ComplexDouble ? DType::Float64 : DType::Float32;
}

Tensor cast_complex_on_device(const Tensor& t, DType dst_dtype) {
    const int index = index_of(t.device());
    const std::vector<int64_t> orig_sizes = t.sizes().vec();
    const int64_t n = t.numel();
    if (n == 0) return empty_on(orig_sizes, dst_dtype, index);
    const bool src_c = is_complex_dtype(t.dtype());
    const bool dst_c = is_complex_dtype(dst_dtype);
    const Tensor dense = t.is_contiguous() ? t : contiguous_on_device(t);

    if (src_c && dst_c) {
        // ComplexFloat <-> ComplexDouble: cast the interleaved 2*N real scalars.
        const DType src_base = complex_component_dtype(t.dtype());
        const DType dst_base = complex_component_dtype(dst_dtype);
        Tensor flat_src(dense.impl()->storage(), {2 * n}, {1}, src_base,
                        dense.impl()->storage_offset() * 2);
        Tensor flat_dst = cast_on_device(flat_src, dst_base);
        return Tensor(flat_dst.impl()->storage(), orig_sizes, dst_dtype);
    }
    if (!src_c && dst_c) {
        // Real/Int -> Complex: pack [re, 0] along dim 1 into contiguous complex storage.
        const DType base_dt = complex_component_dtype(dst_dtype);
        Tensor re_full = dense.dtype() == base_dt ? dense : cast_on_device(dense, base_dt);
        if (!re_full.is_contiguous()) re_full = contiguous_on_device(re_full);
        Tensor re_1d(re_full.impl()->storage(), {n}, {1}, base_dt,
                     re_full.impl()->storage_offset());
        Tensor im_1d = empty_on({n}, base_dt, index);
        memset_on_device(bytes_of(im_1d), 0,
                         static_cast<size_t>(n) * elementSize(base_dt), index);
        Tensor out = empty_on(orig_sizes, dst_dtype, index);
        Tensor out_2d(out.impl()->storage(), {n, 2}, {2, 1}, base_dt, 0);
        static const OpApi stack_api("aclnnStack");
        TP_CHECK(stack_api.valid(), "aclnnStack is missing from the operator library");
        AclArgs args;
        stack_api.run(index, args.tensor_list({re_1d, im_1d}), int64_t{1}, args.tensor(out_2d));
        return out;
    }
    // Complex -> Real/Int: extract real component (column 0 of {n, 2}) and cast.
    const DType base_dt = complex_component_dtype(t.dtype());
    Tensor pair(dense.impl()->storage(), {n, 2}, {2, 1}, base_dt,
                dense.impl()->storage_offset() * 2);
    Tensor re_1d = contiguous_on_device(pair.select(1, 0));
    Tensor re_shaped(re_1d.impl()->storage(), orig_sizes, base_dt);
    return dst_dtype == base_dt ? re_shaped : cast_on_device(re_shaped, dst_dtype);
}

Tensor cast_on_device(const Tensor& t, DType dtype) {
    if (t.dtype() == dtype) return t;
    if (is_complex_dtype(t.dtype()) || is_complex_dtype(dtype)) {
        return cast_complex_on_device(t, dtype);
    }
    if (is_fp8_dtype(t.dtype()) || is_fp8_dtype(dtype)) {
        return cast_fp8_on_device(t, dtype);
    }
    static const OpApi api("aclnnCast");
    TP_CHECK(api.valid(), "aclnnCast is missing from the operator library");
    aclDataType target = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(dtype, &target), "no acl element type for ", dtype);
    Tensor out = empty_on(t.sizes().vec(), dtype, index_of(t.device()));
    if (out.numel() == 0) return out;
    Tensor src_view = t;
    Tensor out_view = out;
    if (t.dim() > kMaxAclDims) {
        Tensor dense_src = t.is_contiguous() ? t : contiguous_on_device(t);
        src_view = Tensor(dense_src.impl()->storage(), {dense_src.numel()}, {1},
                          dense_src.dtype(), dense_src.impl()->storage_offset());
        out_view = Tensor(out.impl()->storage(), {out.numel()}, {1}, out.dtype(),
                          out.impl()->storage_offset());
    }
    AclArgs args;
    const AclTensorRef self = args.tensor(src_view);
    const AclTensorRef result = args.tensor(out_view);
    api.run(index_of(t.device()), self, target, result);
    return out;
}

void cast_into(const Tensor& dst, const Tensor& src) {
    if (dst.numel() == 0) return;
    if (is_complex_dtype(src.dtype()) || is_complex_dtype(dst.dtype())) {
        Tensor converted = cast_complex_on_device(src, dst.dtype());
        copy_on_device(bytes_of(dst), bytes_of(converted),
                       static_cast<size_t>(dst.numel()) * elementSize(dst.dtype()),
                       index_of(dst.device()));
        return;
    }
    if (is_fp8_dtype(src.dtype()) || is_fp8_dtype(dst.dtype())) {
        Tensor converted = cast_fp8_on_device(src, dst.dtype());
        copy_on_device(bytes_of(dst), bytes_of(converted),
                       static_cast<size_t>(dst.numel()) * elementSize(dst.dtype()),
                       index_of(dst.device()));
        return;
    }
    static const OpApi api("aclnnCast");
    TP_CHECK(api.valid(), "aclnnCast is missing from the operator library");
    aclDataType target = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(dst.dtype(), &target), "no acl element type for ", dst.dtype());
    const int index = index_of(dst.device());
    Tensor src_view = src;
    Tensor dst_view = dst;
    if ((src.dim() > kMaxAclDims || dst.dim() > kMaxAclDims) &&
        src.is_contiguous() && dst.is_contiguous()) {
        src_view = Tensor(src.impl()->storage(), {src.numel()}, {1}, src.dtype(),
                          src.impl()->storage_offset());
        dst_view = Tensor(dst.impl()->storage(), {dst.numel()}, {1}, dst.dtype(),
                          dst.impl()->storage_offset());
    }
    AclArgs args;
    const AclTensorRef self = args.tensor(src_view);
    const AclTensorRef result = args.tensor(dst_view);
    api.run(index, self, target, result);
}

Tensor compute_operand(const Tensor& t, DType dtype) {
    if (t.dtype() != dtype) return cast_on_device(t, dtype);
    return t;
}

AclArgs::AclArgs() : impl_(detail::AclArgsPool::get().acquire()) {}

AclArgs::~AclArgs() { detail::release_acl_args_impl(impl_); }

namespace {

void narrow_scalar(const Scalar& value, DType dtype, unsigned char buffer[8]) {
    switch (dtype) {
        case DType::Float32: {
            const float narrowed = value.to<float>();
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::Float16: {
            const Half narrowed(value.to<float>());
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::BFloat16: {
            const BFloat16 narrowed(value.to<float>());
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::Float64: {
            const double narrowed = value.to<double>();
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::Int64: {
            const int64_t narrowed = value.to<int64_t>();
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::Int32: {
            const int32_t narrowed = value.to<int32_t>();
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::Int16: {
            const int16_t narrowed = value.to<int16_t>();
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::Int8: {
            const int8_t narrowed = value.to<int8_t>();
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::UInt8: {
            const uint8_t narrowed = value.to<uint8_t>();
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        case DType::Bool: {
            const bool narrowed = value.to<bool>();
            std::memcpy(buffer, &narrowed, sizeof(narrowed));
            return;
        }
        default:
            TP_CHECK(false, "no acl scalar element type for ", dtype);
    }
}

} // namespace

AclTensorRef AclArgs::tensor(const Tensor& t) {
    return tensor_format(t, ACL_FORMAT_ND);
}

AclTensorRef AclArgs::tensor_0d(const Tensor& t) {
    TP_CHECK(t.dim() == 0, "tensor_0d requires a 0-d tensor, got rank ", t.dim());
    TP_CHECK(t.device().is_privateuse1(), "aclnn operand is not a device tensor");
    aclDataType data_type = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(t.dtype(), &data_type), "no acl element type for ", t.dtype());
    const Storage& storage = t.impl()->storage();
    if (has_pending_p2p()) [[unlikely]] {
        const int dev_idx = index_of(t.device());
        await_pending_p2p_for_ptr(dev_idx, storage.data(), stream(dev_idx));
    }
    const int64_t storage_elems = static_cast<int64_t>(storage.nbytes() / t.itemsize());
    aclTensor* created = aclCreateTensor(
        nullptr, 0, data_type, nullptr, static_cast<int64_t>(t.impl()->storage_offset()),
        ACL_FORMAT_ND, &storage_elems, 1, const_cast<void*>(storage.data()));
    TP_CHECK(created != nullptr, "aclCreateTensor failed for 0-d ", t.dtype());
    impl_->push_tensor(created);
    AclTensorRef view;
    view.ptr = created;
    view.storage = const_cast<void*>(storage.data());
    view.dtype = t.dtype();
    view.storage_offset = static_cast<int64_t>(t.impl()->storage_offset());
    view.storage_elems = storage_elems;
    view.ndim = 0;
    view.owner = impl_;
    return view;
}

AclTensorRef AclArgs::tensor_format(const Tensor& t, aclFormat format) {
    AclTensorRef view = make_tensor(t, format);
    impl_->push_tensor(view.ptr);
    return view;
}

AclTensorRef AclArgs::make_tensor(const Tensor& t, aclFormat format) {
    TP_CHECK(t.device().is_privateuse1(), "aclnn operand is not a device tensor");
    TP_CHECK(t.dim() <= kMaxAclDims, "rank ", t.dim(), " exceeds the acl tensor limit");
    aclDataType data_type = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(t.dtype(), &data_type), "no acl element type for ", t.dtype());
    int64_t dims[kMaxAclDims] = {};
    int64_t strides[kMaxAclDims] = {};
    int64_t ndim = t.dim();
    if (ndim == 0) {
        dims[0] = 1;
        strides[0] = 1;
        ndim = 1;
    } else {
        const IntArrayRef sizes = t.sizes();
        const IntArrayRef tensor_strides = t.stride();
        for (int64_t i = 0; i < ndim; ++i) {
            dims[i] = sizes[static_cast<size_t>(i)];
            strides[i] = tensor_strides[static_cast<size_t>(i)];
            TP_CHECK(strides[i] >= 0, "aclnn operand has a negative stride on dimension ", i);
        }
    }
    const Storage& storage = t.impl()->storage();
    if (has_pending_p2p()) [[unlikely]] {
        const int dev_idx = index_of(t.device());
        await_pending_p2p_for_ptr(dev_idx, storage.data(), stream(dev_idx));
    }
    const int64_t storage_elems = static_cast<int64_t>(storage.nbytes() / t.itemsize());
    aclTensor* created = aclCreateTensor(
        dims, static_cast<uint64_t>(ndim), data_type, strides,
        static_cast<int64_t>(t.impl()->storage_offset()), format, &storage_elems, 1,
        const_cast<void*>(storage.data()));
    TP_CHECK(created != nullptr, "aclCreateTensor failed for ", t.dtype(), " rank ", t.dim());
    AclTensorRef view;
    view.ptr = created;
    view.storage = const_cast<void*>(storage.data());
    view.dtype = t.dtype();
    view.storage_offset = static_cast<int64_t>(t.impl()->storage_offset());
    view.storage_elems = storage_elems;
    view.ndim = static_cast<int32_t>(ndim);
    view.format = format;
    view.owner = impl_;
    std::memcpy(view.sizes, dims, sizeof(int64_t) * static_cast<size_t>(ndim));
    std::memcpy(view.strides, strides, sizeof(int64_t) * static_cast<size_t>(ndim));
    return view;
}

AclMaybeTensorRef AclArgs::maybe_tensor(const std::optional<Tensor>& t) {
    AclMaybeTensorRef view;
    if (t.has_value() && t->defined()) {
        view.tensor = tensor(*t);
        view.defined = true;
    }
    return view;
}

AclMaybeScalarRef AclArgs::maybe_scalar(const std::optional<Scalar>& value, DType dtype) {
    AclMaybeScalarRef view;
    if (value.has_value()) {
        view.scalar = scalar(*value, dtype);
        view.defined = true;
    }
    return view;
}

AclScalarRef AclArgs::scalar(const Scalar& value, DType dtype) {
    aclDataType data_type = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(dtype, &data_type), "no acl element type for ", dtype);
    alignas(8) unsigned char buffer[8] = {};
    narrow_scalar(value, dtype, buffer);
    aclScalar* created = aclCreateScalar(buffer, data_type);
    TP_CHECK(created != nullptr, "aclCreateScalar failed");
    impl_->push_scalar(created);
    AclScalarRef view;
    view.ptr = created;
    std::memcpy(&view.bits, buffer, sizeof(view.bits));
    view.dtype = dtype;
    view.owner = impl_;
    return view;
}

AclScalarListRef AclArgs::scalar_list(const std::vector<Scalar>& values, DType dtype) {
    aclDataType data_type = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(dtype, &data_type), "no acl element type for ", dtype);
    impl_->scalar_list_storage.push_back(std::make_unique<std::vector<AclScalarRef>>());
    std::vector<AclScalarRef>& views = *impl_->scalar_list_storage.back();
    views.reserve(values.size());
    std::vector<aclScalar*> elements;
    elements.reserve(values.size());
    for (const Scalar& value : values) {
        alignas(8) unsigned char buffer[8] = {};
        narrow_scalar(value, dtype, buffer);
        aclScalar* created = aclCreateScalar(buffer, data_type);
        TP_CHECK(created != nullptr, "aclCreateScalar failed for a list entry");
        AclScalarRef view;
        view.ptr = created;
        std::memcpy(&view.bits, buffer, sizeof(view.bits));
        view.dtype = dtype;
        views.push_back(view);
        elements.push_back(created);
    }
    aclScalarList* created = aclCreateScalarList(elements.data(), elements.size());
    TP_CHECK(created != nullptr, "aclCreateScalarList failed");
    impl_->scalar_lists.push_back(created);
    AclScalarListRef ref;
    ref.ptr = created;
    ref.scalars = views.data();
    ref.size = static_cast<int64_t>(views.size());
    ref.owner = impl_;
    return ref;
}

AclIntArrayRef AclArgs::ints(const std::vector<int64_t>& values) {
    aclIntArray* created = aclCreateIntArray(values.data(), values.size());
    TP_CHECK(created != nullptr, "aclCreateIntArray failed");
    impl_->push_int_array(created);
    int64_t* storage = impl_->alloc_ints(values.size());
    for (size_t i = 0; i < values.size(); ++i) storage[i] = values[i];
    AclIntArrayRef view;
    view.ptr = created;
    view.values = storage;
    view.size = static_cast<int64_t>(values.size());
    view.owner = impl_;
    return view;
}

AclBoolArrayRef AclArgs::bools(const std::vector<bool>& values) {
    bool* storage = impl_->alloc_bools(values.size());
    for (size_t i = 0; i < values.size(); ++i) storage[i] = values[i];
    aclBoolArray* created = aclCreateBoolArray(storage, values.size());
    TP_CHECK(created != nullptr, "aclCreateBoolArray failed");
    impl_->push_bool_array(created);
    AclBoolArrayRef view;
    view.ptr = created;
    view.values = storage;
    view.size = static_cast<int64_t>(values.size());
    view.owner = impl_;
    return view;
}

AclTensorListRef AclArgs::tensor_list(const std::vector<Tensor>& tensors) {
    impl_->list_storage.push_back(std::make_unique<std::vector<AclTensorRef>>());
    std::vector<AclTensorRef>& views = *impl_->list_storage.back();
    views.reserve(tensors.size());
    std::vector<aclTensor*> elements;
    elements.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        views.push_back(make_tensor(t, ACL_FORMAT_ND));
        elements.push_back(views.back().ptr);
    }
    aclTensorList* created = aclCreateTensorList(elements.data(), elements.size());
    TP_CHECK(created != nullptr, "aclCreateTensorList failed");
    impl_->tensor_lists.push_back(created);
    AclTensorListRef view;
    view.ptr = created;
    view.tensors = views.data();
    view.size = static_cast<int64_t>(views.size());
    view.owner = impl_;
    return view;
}

std::vector<int64_t> view_shape_of(const aclTensor* tensor) {
    using GetViewShape = int (*)(const aclTensor*, int64_t**, uint64_t*);
    static GetViewShape fn = reinterpret_cast<GetViewShape>(op_api_symbol("aclGetViewShape"));
    TP_CHECK(fn != nullptr, "aclGetViewShape is missing from the operator library");
    int64_t* dims = nullptr;
    uint64_t count = 0;
    TP_CHECK(fn(tensor, &dims, &count) == 0, "aclGetViewShape failed: ", detail::acl_error());
    std::vector<int64_t> shape(dims, dims + count);
    delete[] dims;
    return shape;
}

OpApi::OpApi(const char* name) : name_(name) {
    const std::string workspace_name = std::string(name) + "GetWorkspaceSize";
    get_workspace_ = op_api_symbol(workspace_name.c_str());
    execute_ = op_api_symbol(name);
    const detail::ExecCacheApi& cache = detail::exec_cache_api();
    const char* cache_env = std::getenv("TP_NPU_EXEC_CACHE");
    const bool cache_disabled = cache_env != nullptr && cache_env[0] == '0' && cache_env[1] == '\0';
    cacheable_ = !cache_disabled && cache.find != nullptr &&
                 cache.init != nullptr && cache.set_key != nullptr &&
                 (cache.usable == nullptr || cache.usable(name));
}

} // namespace npu
} // namespace tensorplay
