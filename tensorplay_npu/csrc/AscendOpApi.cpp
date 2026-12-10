#include "AscendOpApi.h"

#include <dlfcn.h>

#include <array>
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
    const char* roots[] = {std::getenv("ASCEND_HOME_PATH"), std::getenv("ASCEND_TOOLKIT_HOME"),
                           "/usr/local/Ascend/ascend-toolkit/latest"};
    for (const char* root : roots) {
        if (root == nullptr) continue;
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

// Ascend C custom operators (built with the CANN custom-op project) ship a
// shared library exporting the same two aclnn entry points as the toolkit
// operator libraries.  Loading it here puts ``aclnnMyOp`` and
// ``aclnnMyOpGetWorkspaceSize`` within reach of ``OpApi``, so a pre-built
// custom-op package joins the toolkit operator lookup.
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
        // A custom library can satisfy names that failed to resolve earlier,
        // and misses are cached, so drop the cache on every load.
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

void* workspace_for(int index, aclrtStream stream, uint64_t nbytes) {
    struct Scratch {
        aclrtStream stream = nullptr;
        void* ptr = nullptr;
        size_t size = 0;
    };
    thread_local std::array<std::vector<Scratch>, 64> scratch;
    TP_CHECK(index >= 0 && index < static_cast<int>(scratch.size()), "device index ", index,
             " out of range");
    std::vector<Scratch>& entries = scratch[static_cast<size_t>(index)];
    for (Scratch& entry : entries) {
        if (entry.stream != stream) continue;
        if (static_cast<uint64_t>(entry.size) >= nbytes) return entry.ptr;
        // Whatever the old buffer still feeds has to drain before it is freed.
        synchronize(index);
        void* grown = nullptr;
        TP_ACL_CHECK(aclrtMalloc(&grown, static_cast<size_t>(nbytes), ACL_MEM_MALLOC_HUGE_FIRST));
        if (entry.ptr != nullptr) TP_ACL_CHECK(aclrtFree(entry.ptr));
        entry.ptr = grown;
        entry.size = static_cast<size_t>(nbytes);
        return entry.ptr;
    }
    void* first = nullptr;
    TP_ACL_CHECK(aclrtMalloc(&first, static_cast<size_t>(nbytes), ACL_MEM_MALLOC_HUGE_FIRST));
    entries.push_back(Scratch{stream, first, static_cast<size_t>(nbytes)});
    return first;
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

Tensor cast_on_device(const Tensor& t, DType dtype) {
    if (t.dtype() == dtype) return t;
    static const OpApi api("aclnnCast");
    TP_CHECK(api.valid(), "aclnnCast is missing from the operator library");
    aclDataType target = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(dtype, &target), "no acl element type for ", dtype);
    Tensor out = empty_on(t.sizes().vec(), dtype, index_of(t.device()));
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef self = args.tensor(t);
    const AclTensorRef result = args.tensor(out);
    api.run(index_of(t.device()), self, target, result);
    return out;
}

void cast_into(const Tensor& dst, const Tensor& src) {
    static const OpApi api("aclnnCast");
    TP_CHECK(api.valid(), "aclnnCast is missing from the operator library");
    aclDataType target = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(dst.dtype(), &target), "no acl element type for ", dst.dtype());
    if (dst.numel() == 0) return;
    const int index = index_of(dst.device());
    AclArgs args;
    const AclTensorRef self = args.tensor(src);
    const AclTensorRef result = args.tensor(dst);
    api.run(index, self, target, result);
}

Tensor compute_operand(const Tensor& t, DType dtype) {
    if (t.dtype() != dtype) return cast_on_device(t, dtype);
    return t;
}

// Descriptor storage shared between the calling thread (which builds the
// views) and the queued launch (which consumes them on the worker thread).
struct AclArgs::AclArgsImpl {
    std::vector<aclTensor*> tensors_;
    std::vector<aclScalar*> scalars_;
    std::vector<aclIntArray*> arrays_;
    std::vector<aclBoolArray*> bool_arrays_;
    std::vector<aclTensorList*> tensor_lists_;
    std::vector<aclScalarList*> scalar_lists_;
    std::vector<std::unique_ptr<bool[]>> bool_storage_;
    // Each list's element views live in their own heap vector so a later
    // descriptor does not move them.
    std::vector<std::unique_ptr<std::vector<AclTensorRef>>> list_storage_;
    std::vector<std::unique_ptr<std::vector<AclScalarRef>>> scalar_list_storage_;
    // Owned copies of the int-array values.  The AclIntArrayRef keeps a
    // pointer for the executor-cache hash, so the buffer must outlive the
    // call even when the caller passed a temporary (``args.ints({0, 0})``).
    std::vector<std::unique_ptr<int64_t[]>> int_storage_;

    ~AclArgsImpl() {
        for (aclTensor* tensor : tensors_) aclDestroyTensor(tensor);
        for (aclScalar* scalar : scalars_) aclDestroyScalar(scalar);
        for (aclIntArray* array : arrays_) aclDestroyIntArray(array);
        for (aclBoolArray* array : bool_arrays_) aclDestroyBoolArray(array);
        // A list owns the element descriptors it was built from, so they are
        // not in ``tensors_`` and are released with the list.
        for (aclTensorList* list : tensor_lists_) aclDestroyTensorList(list);
        for (aclScalarList* list : scalar_lists_) aclDestroyScalarList(list);
    }
};

AclArgs::AclArgs() : impl_(std::make_shared<AclArgsImpl>()) {}

AclArgs::~AclArgs() = default;

namespace {

// ``value`` narrowed to ``dtype``, as the bytes an aclScalar carries.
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
    const int64_t storage_elems = static_cast<int64_t>(storage.nbytes() / t.itemsize());
    aclTensor* created = aclCreateTensor(
        nullptr, 0, data_type, nullptr, static_cast<int64_t>(t.impl()->storage_offset()),
        ACL_FORMAT_ND, &storage_elems, 1, const_cast<void*>(storage.data()));
    TP_CHECK(created != nullptr, "aclCreateTensor failed for 0-d ", t.dtype());
    impl_->tensors_.push_back(created);
    AclTensorRef view;
    view.ptr = created;
    view.storage = const_cast<void*>(storage.data());
    view.dtype = t.dtype();
    view.storage_offset = static_cast<int64_t>(t.impl()->storage_offset());
    view.storage_elems = storage_elems;
    view.ndim = 0;
    // The descriptor must outlive this frame when the launch is pipelined.
    view.keep = impl_;
    return view;
}

AclTensorRef AclArgs::tensor_format(const Tensor& t, aclFormat format) {
    AclTensorRef view = make_tensor(t, format);
    impl_->tensors_.push_back(view.ptr);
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
        // A 0-d tensor reads as one element: the operator sees a 1-d view
        // of the same memory.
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
    // The descriptor addresses the whole storage with the view's offset, so
    // its bounds cover any slice of that storage.
    const Storage& storage = t.impl()->storage();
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
    view.keep = impl_;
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
    impl_->scalars_.push_back(created);
    AclScalarRef view;
    view.ptr = created;
    std::memcpy(&view.bits, buffer, sizeof(view.bits));
    view.dtype = dtype;
    view.keep = impl_;
    return view;
}

AclScalarListRef AclArgs::scalar_list(const std::vector<Scalar>& values, DType dtype) {
    aclDataType data_type = ACL_DT_UNDEFINED;
    TP_CHECK(acl_dtype_of(dtype, &data_type), "no acl element type for ", dtype);
    impl_->scalar_list_storage_.push_back(std::unique_ptr<std::vector<AclScalarRef>>(
        new std::vector<AclScalarRef>()));
    std::vector<AclScalarRef>& views = *impl_->scalar_list_storage_.back();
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
    // The list takes ownership of the element descriptors; they are released
    // by ``aclDestroyScalarList`` and are not registered for a separate
    // release here.
    aclScalarList* created = aclCreateScalarList(elements.data(), elements.size());
    TP_CHECK(created != nullptr, "aclCreateScalarList failed");
    impl_->scalar_lists_.push_back(created);
    AclScalarListRef ref;
    ref.ptr = created;
    ref.scalars = views.data();
    ref.size = static_cast<int64_t>(views.size());
    ref.keep = impl_;
    return ref;
}

AclIntArrayRef AclArgs::ints(const std::vector<int64_t>& values) {
    aclIntArray* created = aclCreateIntArray(values.data(), values.size());
    TP_CHECK(created != nullptr, "aclCreateIntArray failed");
    impl_->arrays_.push_back(created);
    // Keep our own copy: the descriptor copies the values, but the returned
    // view is still read by the executor-cache hash after this call returns,
    // and the caller may have passed a temporary vector.
    impl_->int_storage_.push_back(std::unique_ptr<int64_t[]>(new int64_t[values.size() + 1]));
    int64_t* storage = impl_->int_storage_.back().get();
    for (size_t i = 0; i < values.size(); ++i) storage[i] = values[i];
    AclIntArrayRef view;
    view.ptr = created;
    view.values = storage;
    view.size = static_cast<int64_t>(values.size());
    view.keep = impl_;
    return view;
}

AclBoolArrayRef AclArgs::bools(const std::vector<bool>& values) {
    impl_->bool_storage_.push_back(std::unique_ptr<bool[]>(new bool[values.size() + 1]));
    bool* storage = impl_->bool_storage_.back().get();
    for (size_t i = 0; i < values.size(); ++i) storage[i] = values[i];
    aclBoolArray* created = aclCreateBoolArray(storage, values.size());
    TP_CHECK(created != nullptr, "aclCreateBoolArray failed");
    impl_->bool_arrays_.push_back(created);
    AclBoolArrayRef view;
    view.ptr = created;
    view.values = storage;
    view.size = static_cast<int64_t>(values.size());
    view.keep = impl_;
    return view;
    return view;
}

AclTensorListRef AclArgs::tensor_list(const std::vector<Tensor>& tensors) {
    impl_->list_storage_.push_back(std::unique_ptr<std::vector<AclTensorRef>>(
        new std::vector<AclTensorRef>()));
    std::vector<AclTensorRef>& views = *impl_->list_storage_.back();
    views.reserve(tensors.size());
    std::vector<aclTensor*> elements;
    elements.reserve(tensors.size());
    // The list takes ownership of these descriptors; they are released by
    // ``aclDestroyTensorList`` and must not be registered for a separate
    // release here.
    for (const Tensor& t : tensors) {
        views.push_back(make_tensor(t, ACL_FORMAT_ND));
        elements.push_back(views.back().ptr);
    }
    aclTensorList* created = aclCreateTensorList(elements.data(), elements.size());
    TP_CHECK(created != nullptr, "aclCreateTensorList failed");
    impl_->tensor_lists_.push_back(created);
    AclTensorListRef view;
    view.ptr = created;
    view.tensors = views.data();
    view.size = static_cast<int64_t>(views.size());
    view.keep = impl_;
    return view;
}

std::vector<int64_t> view_shape_of(const aclTensor* tensor) {
    // ``aclGetViewShape`` hands the extents back in an array the caller frees.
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
    // The toolkit's per-thread executor cache keeps the tiling phase of one
    // launch off the critical path: without it every call pays phase one again
    // (29.9us for aclnnMedian, against ~0.5us for a hit).  It only pays off
    // when the same tensor addresses come back, though, and a miss costs the
    // key build plus the store.  Family sweeps measured both sides of that:
    // activation 21.5->18.4us and unary 18.1->17.7us geomean (helps), binary
    // 22.6->23.3us with div_.Scalar 16.1->52.8us and add_.Scalar 15.6->51.9us
    // (hurts badly, the cache never hits there and every miss pins the
    // executor).  So it stays opt-in: TP_NPU_EXEC_CACHE=1 enables it.
    const detail::ExecCacheApi& cache = detail::exec_cache_api();
    const char* cache_env = std::getenv("TP_NPU_EXEC_CACHE");
    const bool cache_disabled = cache_env != nullptr && cache_env[0] == '0' && cache_env[1] == '\0';
    cacheable_ = !cache_disabled && cache.find != nullptr &&
                 cache.init != nullptr && cache.set_key != nullptr &&
                 (cache.usable == nullptr || cache.usable(name));
}

} // namespace npu
} // namespace tensorplay
