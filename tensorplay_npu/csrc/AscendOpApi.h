#pragma once

// aclnn launch plumbing: element type mapping, aclTensor and aclScalar
// views over device tensors, and the two-phase call with the executor
// cache the operator library keeps per thread.

#include <acl/acl.h>
#include <aclnn/acl_meta.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "AscendRuntime.h"
#include "Exception.h"
#include "Scalar.h"
#include "Tensor.h"

namespace tensorplay {
namespace npu {

constexpr int kMaxAclDims = 8;

// acl element type for ``dtype``; false when the device has none.
bool acl_dtype_of(DType dtype, aclDataType* data_type);

// Load shared libraries that export Ascend C custom operators (built with
// the CANN custom-op project), so their ``aclnnXxx`` entry points resolve
// for ``OpApi``.  ``paths`` is a ':'-separated list of library paths or
// bare names; it is also seeded from ``$TENSORPLAY_NPU_CUSTOM_OPS``.
void load_custom_op_libraries(const char* paths);

// The floating types the native math kernels compute in.
inline bool is_native_float(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float16 || dtype == DType::BFloat16;
}

// Element type two operands compute in: the dimensioned operand's type wins
// over a 0-d one of the same kind, otherwise the usual promotion.
DType binary_result_dtype(const Tensor& a, const Tensor& b);

// ``t`` (a device tensor) converted to ``dtype`` on its device; ``t``
// itself when it already has that dtype.
Tensor cast_on_device(const Tensor& t, DType dtype);

// ``src`` converted into ``dst`` itself, one pass: ``dst`` must be dense
// (contiguous from its storage base) and have ``src``'s shape.
void cast_into(const Tensor& dst, const Tensor& src);

// ``t`` in the compute type: the view itself when the types agree,
// otherwise a cast into a fresh dense tensor.
Tensor compute_operand(const Tensor& t, DType dtype);

// Views of one launch's arguments.  Each carries the descriptor metadata
// phase one saw, so the executor cache can tell two calls apart; the data
// pointer itself stays out of that key, because a cache hit patches the
// addresses of the cached plan from the list below.
struct AclTensorRef {
    aclTensor* ptr = nullptr;
    void* storage = nullptr;
    DType dtype = DType::Float32;
    int64_t sizes[kMaxAclDims] = {};
    int64_t strides[kMaxAclDims] = {};
    int64_t storage_offset = 0;
    int64_t storage_elems = 0;
    int32_t ndim = 0;
    aclFormat format = ACL_FORMAT_ND;
    // Keeps the AclArgs descriptor storage alive when the launch is queued
    // onto the worker thread.
    std::shared_ptr<void> keep;
    operator aclTensor*() const { return ptr; }
};

struct AclScalarRef {
    aclScalar* ptr = nullptr;
    uint64_t bits = 0;
    DType dtype = DType::Float32;
    std::shared_ptr<void> keep;
    operator aclScalar*() const { return ptr; }
};

struct AclIntArrayRef {
    aclIntArray* ptr = nullptr;
    const int64_t* values = nullptr;
    int64_t size = 0;
    std::shared_ptr<void> keep;
    operator aclIntArray*() const { return ptr; }
};

struct AclBoolArrayRef {
    aclBoolArray* ptr = nullptr;
    const bool* values = nullptr;
    int64_t size = 0;
    std::shared_ptr<void> keep;
    operator aclBoolArray*() const { return ptr; }
};

// A list argument (``aclTensorList``), used by operators such as cat that
// read a variable number of tensors.  ``tensors`` points into storage owned
// by the AclArgs that produced the view, so the executor-cache hash can keep
// reading it after the call returns.
struct AclTensorListRef {
    aclTensorList* ptr = nullptr;
    const AclTensorRef* tensors = nullptr;
    int64_t size = 0;
    std::shared_ptr<void> keep;
    operator aclTensorList*() const { return ptr; }
};

// A list of scalars (``aclScalarList``), for the foreach forms that carry
// one constant per entry.
struct AclScalarListRef {
    aclScalarList* ptr = nullptr;
    const AclScalarRef* scalars = nullptr;
    int64_t size = 0;
    std::shared_ptr<void> keep;
    operator aclScalarList*() const { return ptr; }
};

// An optional tensor argument: absent arguments hand the operator a null
// pointer, which is how aclnn spells "not provided".
struct AclMaybeTensorRef {
    AclTensorRef tensor;
    bool defined = false;
    operator aclTensor*() const { return defined ? tensor.ptr : nullptr; }
};

// An optional scalar argument (a clamp bound, for example).  Absent bounds
// are the null pointer, so one launch can name zero, one or two bounds.
struct AclMaybeScalarRef {
    AclScalarRef scalar;
    bool defined = false;
    operator aclScalar*() const { return defined ? scalar.ptr : nullptr; }
};

// Owns the acl descriptors created for one launch.
class AclArgs {
public:
    AclArgs() = default;
    AclArgs(const AclArgs&) = delete;
    AclArgs& operator=(const AclArgs&) = delete;
    ~AclArgs();

    // ``t`` must live on a device with a supported rank and type.  The view
    // is described as it is: real strides and storage extent, so an operand
    // that is a transposed or sliced view is read without a repack.  A
    // negative stride has no such descriptor and is refused.
    AclTensorRef tensor(const Tensor& t);
    // Same as tensor() but with an explicit memory format (NCHW for conv/pooling).
    AclTensorRef tensor_format(const Tensor& t, aclFormat format);
    // Creates a true 0-d aclTensor (viewDimsNum=0) for operators that require
    // a scalar output.  The tensor must be 0-d.
    AclTensorRef tensor_0d(const Tensor& t);
    // ``t`` when it holds a value, a null pointer otherwise.
    AclMaybeTensorRef maybe_tensor(const std::optional<Tensor>& t);
    // ``value`` narrowed to ``dtype``.
    AclScalarRef scalar(const Scalar& value, DType dtype);
    // ``value`` when it holds a value, a null pointer otherwise.
    AclMaybeScalarRef maybe_scalar(const std::optional<Scalar>& value, DType dtype);
    // ``values`` must outlive the launch (a temporary is fine: the view is
    // read before the call returns).
    AclIntArrayRef ints(const std::vector<int64_t>& values);
    // Boolean flags, for operators whose arguments are `bool[]`.
    AclBoolArrayRef bools(const std::vector<bool>& values);
    // A variable-length tensor list, for operators that read `Tensor[]`.
    AclTensorListRef tensor_list(const std::vector<Tensor>& tensors);
    // Constants of one element type, for operators that read `Scalar[]`.
    AclScalarListRef scalar_list(const std::vector<Scalar>& values, DType dtype);

private:
    // Builds the descriptor without transferring ownership to this object.
    AclTensorRef make_tensor(const Tensor& t, aclFormat format);

    // Descriptor storage lives in a shared impl so a launch can move the
    // arguments onto the worker thread: the descriptors stay alive until the
    // last reference (the queued task) drops them.
    struct AclArgsImpl;
    std::shared_ptr<AclArgsImpl> impl_;
};

namespace detail {

template <typename T>
struct acl_arg {
    using type = T;
};
template <>
struct acl_arg<AclTensorRef> {
    using type = aclTensor*;
};
template <>
struct acl_arg<AclScalarRef> {
    using type = aclScalar*;
};
template <>
struct acl_arg<AclIntArrayRef> {
    using type = aclIntArray*;
};
template <>
struct acl_arg<AclBoolArrayRef> {
    using type = aclBoolArray*;
};
template <>
struct acl_arg<AclMaybeTensorRef> {
    using type = aclTensor*;
};
template <>
struct acl_arg<AclTensorListRef> {
    using type = aclTensorList*;
};
template <>
struct acl_arg<AclScalarListRef> {
    using type = aclScalarList*;
};
template <>
struct acl_arg<AclMaybeScalarRef> {
    using type = aclScalar*;
};

template <typename A>
typename acl_arg<A>::type native_arg(A value) {
    return static_cast<typename acl_arg<A>::type>(value);
}

inline void hash_mix(uint64_t& h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
}

inline void hash_arg(uint64_t& h, const AclTensorRef& t) {
    hash_mix(h, static_cast<uint64_t>(t.dtype));
    hash_mix(h, static_cast<uint64_t>(t.ndim));
    for (int32_t i = 0; i < t.ndim; ++i) {
        hash_mix(h, static_cast<uint64_t>(t.sizes[i]));
        hash_mix(h, static_cast<uint64_t>(t.strides[i]));
    }
    hash_mix(h, static_cast<uint64_t>(t.storage_offset));
    hash_mix(h, static_cast<uint64_t>(t.storage_elems));
}

inline void hash_arg(uint64_t& h, const AclScalarRef& s) {
    hash_mix(h, s.bits);
    hash_mix(h, static_cast<uint64_t>(s.dtype));
}

inline void hash_arg(uint64_t& h, const AclIntArrayRef& a) {
    hash_mix(h, static_cast<uint64_t>(a.size));
    for (int64_t i = 0; i < a.size; ++i) hash_mix(h, static_cast<uint64_t>(a.values[i]));
}

inline void hash_arg(uint64_t& h, const AclBoolArrayRef& a) {
    hash_mix(h, static_cast<uint64_t>(a.size));
    for (int64_t i = 0; i < a.size; ++i) hash_mix(h, a.values[i] ? 1u : 0u);
}

inline void hash_arg(uint64_t& h, const AclMaybeTensorRef& t) {
    hash_mix(h, t.defined ? 1u : 0u);
    if (t.defined) hash_arg(h, t.tensor);
}

inline void hash_arg(uint64_t& h, const AclMaybeScalarRef& s) {
    hash_mix(h, s.defined ? 1u : 0u);
    if (s.defined) hash_arg(h, s.scalar);
}

inline void hash_arg(uint64_t& h, const AclTensorListRef& l) {
    hash_mix(h, static_cast<uint64_t>(l.size));
    for (int64_t i = 0; i < l.size; ++i) hash_arg(h, l.tensors[i]);
}

inline void hash_arg(uint64_t& h, const AclScalarListRef& l) {
    hash_mix(h, static_cast<uint64_t>(l.size));
    for (int64_t i = 0; i < l.size; ++i) hash_arg(h, l.scalars[i]);
}

inline void hash_arg(uint64_t& h, int64_t v) { hash_mix(h, static_cast<uint64_t>(v)); }
inline void hash_arg(uint64_t& h, int32_t v) { hash_mix(h, static_cast<uint64_t>(v)); }
inline void hash_arg(uint64_t& h, uint64_t v) { hash_mix(h, v); }
inline void hash_arg(uint64_t& h, bool v) { hash_mix(h, v ? 1u : 0u); }
inline void hash_arg(uint64_t& h, double v) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v), "double is not 64 bits");
    std::memcpy(&bits, &v, sizeof(bits));
    hash_mix(h, bits);
}
inline void hash_arg(uint64_t& h, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    hash_mix(h, static_cast<uint64_t>(bits));
}
inline void hash_arg(uint64_t& h, aclDataType v) { hash_mix(h, static_cast<uint64_t>(v)); }
inline void hash_arg(uint64_t& h, const char* v) {
    for (; v != nullptr && *v != '\0'; ++v) hash_mix(h, static_cast<unsigned char>(*v));
}

// The executor cache keys on the serialized call signature.  The byte format
// follows the operator library's own launch record: for a tensor the view
// shape, the element type, a separator, the strides, the storage offset, the
// storage length and the layout; arrays close with their element count.
inline void append_arg(std::string& buf, const AclTensorRef& t) {
    buf.append(reinterpret_cast<const char*>(t.sizes), sizeof(int64_t) * t.ndim);
    buf.append(reinterpret_cast<const char*>(&t.dtype), sizeof(t.dtype));
    buf.append(",", 1);
    buf.append(reinterpret_cast<const char*>(t.strides), sizeof(int64_t) * t.ndim);
    buf.append(reinterpret_cast<const char*>(&t.storage_offset), sizeof(t.storage_offset));
    buf.append(reinterpret_cast<const char*>(&t.storage_elems), sizeof(t.storage_elems));
    buf.append(reinterpret_cast<const char*>(&t.format), sizeof(t.format));
}
inline void append_arg(std::string& buf, const AclScalarRef& s) {
    buf.append(reinterpret_cast<const char*>(&s.bits), sizeof(s.bits));
    buf.append(reinterpret_cast<const char*>(&s.dtype), sizeof(s.dtype));
}
inline void append_arg(std::string& buf, const AclIntArrayRef& a) {
    buf.append(reinterpret_cast<const char*>(a.values), sizeof(int64_t) * a.size);
    buf.append(reinterpret_cast<const char*>(&a.size), sizeof(a.size));
}
inline void append_arg(std::string& buf, const AclBoolArrayRef& a) {
    for (int64_t i = 0; i < a.size; ++i) {
        const uint8_t raw = a.values[i] ? 1 : 0;
        buf.append(reinterpret_cast<const char*>(&raw), 1);
    }
    buf.append(reinterpret_cast<const char*>(&a.size), sizeof(a.size));
}
inline void append_arg(std::string& buf, const AclMaybeTensorRef& t) {
    if (!t.defined) {
        buf.append(",", 1);
        return;
    }
    append_arg(buf, t.tensor);
}
inline void append_arg(std::string& buf, const AclMaybeScalarRef& s) {
    if (s.defined) append_arg(buf, s.scalar);
}
inline void append_arg(std::string& buf, int64_t v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void append_arg(std::string& buf, int v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void append_arg(std::string& buf, uint64_t v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void append_arg(std::string& buf, bool v) {
    const uint8_t raw = v ? 1 : 0;
    buf.append(reinterpret_cast<const char*>(&raw), 1);
}
inline void append_arg(std::string& buf, double v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void append_arg(std::string& buf, aclDataType v) {
    append_arg(buf, static_cast<uint64_t>(v));
}
inline void append_arg(std::string& buf, int8_t v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
template <typename... A>
inline void append_args(std::string& buf, const A&... args) {
    (append_arg(buf, args), ...);
}

// The operator library's per-thread executor cache.  The lookup key is the
// serialized call signature: operator name, argument values, stream.
struct ExecCacheApi {
    void (*init)() = nullptr;
    void (*uninit)() = nullptr;
    void (*set_key)(const uint8_t*, size_t) = nullptr;
    aclOpExecutor* (*find)(const uint8_t*, size_t, uint64_t*) = nullptr;
    bool (*usable)(const char*) = nullptr;
    void (*add_tensor_addr)(void*) = nullptr;
};

const ExecCacheApi& exec_cache_api();

// Every tensor argument's storage base goes into the cache's per-thread
// address list, in call order.  A hit rewrites the cached plan's tensor
// addresses from that list, so the list has to describe this call even
// though its addresses never take part in the key.
template <typename A>
inline void note_tensor_addr(const ExecCacheApi&, const A&) {}
inline void note_tensor_addr(const ExecCacheApi& cache, const AclTensorRef& t) {
    cache.add_tensor_addr(t.storage);
}
inline void note_tensor_addr(const ExecCacheApi& cache, const AclMaybeTensorRef& t) {
    if (t.defined) cache.add_tensor_addr(t.tensor.storage);
}
inline void note_tensor_addr(const ExecCacheApi& cache, const AclTensorListRef& l) {
    for (int64_t i = 0; i < l.size; ++i) cache.add_tensor_addr(l.tensors[i].storage);
}
template <typename... A>
inline void note_tensor_addrs(const ExecCacheApi& cache, A... args) {
    (note_tensor_addr(cache, args), ...);
}

// Grow-only device scratch reused by every launch of this thread.
void* workspace_for(int index, uint64_t nbytes);

// Per-device worker that runs launches off the calling thread, so
// back-to-back calls pipeline instead of serializing the CPU-side setup
// behind the device.  Slots are allocated once and never freed: the worker
// lives as long as the process.
class TaskQueue {
public:
    static TaskQueue& get() {
        static TaskQueue queue;
        return queue;
    }

    void enqueue(int index, std::function<void()> task) {
        Slot& slot = slot_at(index);
        std::unique_lock<std::mutex> lock(slot.mu);
        slot.tasks.push_back(std::move(task));
        if (!slot.worker.joinable()) {
            slot.worker = std::thread([this, index] { work(index); });
        }
        slot.cv.notify_one();
    }

    // Blocks until every task submitted so far for ``index`` has run.  Call
    // this before any host-side wait (stream/device synchronize) so queued
    // launches cannot slip past it.
    void drain(int index) {
        Slot& slot = slot_at(index);
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        {
            std::unique_lock<std::mutex> lock(slot.mu);
            slot.tasks.push_back([&] {
                std::lock_guard<std::mutex> guard(mu);
                done = true;
                cv.notify_one();
            });
            slot.cv.notify_one();
        }
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return done; });
    }

private:
    struct Slot {
        std::deque<std::function<void()>> tasks;
        std::mutex mu;
        std::condition_variable cv;
        std::thread worker;
    };

    Slot& slot_at(int index) {
        static std::vector<std::unique_ptr<Slot>> slots(64);
        auto& slot = slots[static_cast<size_t>(index)];
        if (slot == nullptr) slot = std::make_unique<Slot>();
        return *slot;
    }

    void work(int index) {
        Slot& slot = slot_at(index);
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(slot.mu);
                slot.cv.wait(lock, [&] { return !slot.tasks.empty(); });
                task = std::move(slot.tasks.front());
                slot.tasks.pop_front();
            }
            task();
        }
    }
};

// The pipeline is on by default, matching the launcher behaviour of the
// reference frontend; ``TP_NPU_PIPELINE=0`` restores synchronous launches.
inline bool pipeline_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("TP_NPU_PIPELINE");
        return env == nullptr || env[0] != '0';
    }();
    return enabled;
}

inline const char* acl_error() {
    const char* message = aclGetRecentErrMsg();
    return message != nullptr ? message : "(no runtime message)";
}

// Opt-in launch tracing (TP_NPU_TRACE=1) prints where a call spends its
// host time: the executor-cache lookup, the aclnn workspace query (phase one)
// and the launch (phase two).  Compiled in, dormant unless the env is set.
inline bool trace_enabled() {
    static const bool on = std::getenv("TP_NPU_TRACE") != nullptr;
    return on;
}
inline void trace_now(timespec* ts) { clock_gettime(CLOCK_MONOTONIC, ts); }
inline double trace_us(const timespec& a, const timespec& b) {
    return static_cast<double>(b.tv_sec - a.tv_sec) * 1e6 +
           static_cast<double>(b.tv_nsec - a.tv_nsec) / 1e3;
}

} // namespace detail

// One aclnn operator, resolved from the operator library on first use.
// ``run`` takes the arguments in call order: tensor and scalar views, or
// plain values such as dimensions.  A cache hit skips phase one entirely.
class OpApi {
public:
    explicit OpApi(const char* name);

    bool valid() const { return get_workspace_ != nullptr && execute_ != nullptr; }

    template <typename... A>
    void run(int index, A... args) const {
        if (detail::pipeline_enabled()) {
            // The worker thread runs phase 1 (CPU-heavy descriptor parsing)
            // and phase 2 back to back; the calling thread returns right away
            // so consecutive calls pipeline behind the device.
            detail::TaskQueue::get().enqueue(
                index, [this, index, args...]() { launch_body(index, args...); });
        } else {
            launch_body(index, args...);
        }
    }

    template <typename... A>
    void launch_body(int index, A... args) const {
        const bool trace = detail::trace_enabled();
        timespec t_start{}, t_hash{}, t_cache{}, t_phase1{}, t_phase2{};
        if (trace) detail::trace_now(&t_start);
        DeviceGuard guard(index);
        aclrtStream stream = npu::stream(index);
        uint64_t key = 0;
        if (trace) {
            key = 0xcbf29ce484222325ull;
            for (const char* p = name_; *p != '\0'; ++p) {
                detail::hash_mix(key, static_cast<unsigned char>(*p));
            }
            (detail::hash_arg(key, args), ...);
            detail::hash_mix(key, static_cast<uint64_t>(index));
            detail::hash_mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream)));
        }
        if (trace) detail::trace_now(&t_hash);

        const detail::ExecCacheApi& cache = detail::exec_cache_api();
        const bool cacheable =
            cacheable_ && cache_misses_.load(std::memory_order_relaxed) < kCacheMissBudget &&
            cache.find != nullptr && cache.init != nullptr &&
            cache.set_key != nullptr && cache.add_tensor_addr != nullptr;
        uint64_t workspace_size = 0;
        aclOpExecutor* executor = nullptr;
        bool cache_live = false;
        std::string cache_buf;
        if (cacheable) {
            cache.init();
            cache_live = true;
            // The library arms its per-operator caching when the caller asks
            // whether caching is allowed; without this question the store
            // never engages.
            if (cache.usable != nullptr) cache.usable(name_);
            cache_buf.append(name_);
            detail::append_args(cache_buf, args...);
            detail::append_arg(cache_buf, static_cast<uint64_t>(index));
            detail::append_arg(cache_buf,
                               static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream)));
            detail::note_tensor_addrs(cache, args...);
            cache.set_key(reinterpret_cast<const uint8_t*>(cache_buf.data()), cache_buf.size());
            executor = cache.find(reinterpret_cast<const uint8_t*>(cache_buf.data()),
                                  cache_buf.size(), &workspace_size);
        }
        if (trace) detail::trace_now(&t_cache);
        const bool cache_hit = executor != nullptr;
        if (cacheable && !cache_hit) cache_misses_.fetch_add(1, std::memory_order_relaxed);
        struct Release {
            const detail::ExecCacheApi* cache;
            bool live;
            bool traced;
            const std::string* buf;
            ~Release() {
                if (!live) return;
                if (!traced) {
                    cache->uninit();
                } else {
                    timespec before{}, after{};
                    detail::trace_now(&before);
                    cache->uninit();
                    detail::trace_now(&after);
                    std::fprintf(stderr, "[TPTRACE]   uninit                   %.2fus\n",
                                 detail::trace_us(before, after));
                }
                if (buf != nullptr) {
                    uint64_t probe_ws = 0;
                    aclOpExecutor* probe =
                        cache->find(reinterpret_cast<const uint8_t*>(buf->data()), buf->size(),
                                    &probe_ws);
                    std::fprintf(stderr, "[TPTRACE]   post-uninit stored=%d probe_ws=%llu\n",
                                 probe != nullptr ? 1 : 0,
                                 static_cast<unsigned long long>(probe_ws));
                }
            }
        } release{&cache, cache_live, trace, trace ? &cache_buf : nullptr};

        if (executor == nullptr) {
            using Phase1 = aclnnStatus (*)(typename detail::acl_arg<A>::type..., uint64_t*,
                                           aclOpExecutor**);
            const aclnnStatus status = reinterpret_cast<Phase1>(get_workspace_)(
                detail::native_arg(args)..., &workspace_size, &executor);
            TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_,
                     " workspace query failed: ", detail::acl_error());
            TP_CHECK(executor != nullptr, "aclnn ", name_, " produced no executor");
        }
        if (trace) {
            detail::trace_now(&t_phase1);
            if (!cache_hit && cacheable) {
                uint64_t probe_ws = 0;
                aclOpExecutor* probe = cache.find(
                    reinterpret_cast<const uint8_t*>(cache_buf.data()), cache_buf.size(),
                    &probe_ws);
                std::fprintf(stderr,
                             "[TPTRACE]   store-check %-18s key=%016llx stored=%d probe_ws=%llu\n",
                             name_, static_cast<unsigned long long>(key), probe != nullptr ? 1 : 0,
                             static_cast<unsigned long long>(probe_ws));
            }
        }
        void* workspace = workspace_size == 0 ? nullptr
                                              : detail::workspace_for(index, workspace_size);
        using Phase2 = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
        const aclnnStatus status =
            reinterpret_cast<Phase2>(execute_)(workspace, workspace_size, executor, stream);
        TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_, " failed: ", detail::acl_error());
        if (trace) {
            detail::trace_now(&t_phase2);
            static thread_local int printed = 0;
            static const int limit = [] {
                const char* env = std::getenv("TP_NPU_TRACE_LIMIT");
                return env != nullptr ? std::atoi(env) : 40;
            }();
            if (printed < limit) {
                std::fprintf(
                    stderr,
                    "[TPTRACE] %-22s ws=%p/%llu key=%016llx cacheable=%d hit=%d hash=%.2fus "
                    "cache=%.2fus phase1=%.2fus phase2=%.2fus total=%.2fus\n",
                    name_, workspace, static_cast<unsigned long long>(workspace_size),
                    static_cast<unsigned long long>(key), cacheable ? 1 : 0, cache_hit ? 1 : 0,
                    detail::trace_us(t_start, t_hash), detail::trace_us(t_hash, t_cache),
                    detail::trace_us(t_cache, t_phase1), detail::trace_us(t_phase1, t_phase2),
                    detail::trace_us(t_start, t_phase2));
                ++printed;
            }
        }
    }

    // Launches an operator whose output extents the device only decides while
    // it runs (masked_select, nonzero, unique).  The call waits for the device
    // before returning, so the caller can read the real shape back from its
    // output descriptor with ``view_shape_of``.  The executor cache is
    // bypassed: a cached plan holds the descriptors of the call that built it,
    // not the fresh ones this call passes in, so the shape read back would be
    // stale.
    template <typename... A>
    void run_dynamic(int index, A... args) const {
        DeviceGuard guard(index);
        aclrtStream stream = npu::stream(index);
        // The reference implementation surrounds a synchronising launch with
        // the cache's per-thread setup under the null key: nothing is looked
        // up, but the executor this call creates is handed back to the
        // thread-local on the way out instead of being leaked.
        const detail::ExecCacheApi& cache = detail::exec_cache_api();
        const bool session = cache.init != nullptr && cache.uninit != nullptr;
        if (session) {
            cache.init();
            if (cache.set_key != nullptr) cache.set_key(nullptr, 0);
        }
        struct EndSession {
            const detail::ExecCacheApi* cache;
            bool live;
            ~EndSession() {
                if (live) cache->uninit();
            }
        } end_session{&cache, session};
        uint64_t workspace_size = 0;
        aclOpExecutor* executor = nullptr;
        using Phase1 = aclnnStatus (*)(typename detail::acl_arg<A>::type..., uint64_t*,
                                       aclOpExecutor**);
        aclnnStatus status = reinterpret_cast<Phase1>(get_workspace_)(
            detail::native_arg(args)..., &workspace_size, &executor);
        TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_,
                 " workspace query failed: ", detail::acl_error());
        TP_CHECK(executor != nullptr, "aclnn ", name_, " produced no executor");
        void* workspace = workspace_size == 0 ? nullptr
                                              : detail::workspace_for(index, workspace_size);
        using Phase2 = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
        status = reinterpret_cast<Phase2>(execute_)(workspace, workspace_size, executor, stream);
        TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_, " failed: ", detail::acl_error());
        // The output extents live on the device until the launch completes.
        synchronize(index);
    }

private:
    // The toolkit cache only pays off when the same tensor addresses come
    // back: a hit skips phase one (29.9us for aclnnMedian, 0.02us once cached),
    // a miss costs the key build plus a store.  Operators whose inputs and
    // outputs are freshly allocated every call never hit, and there the
    // stores pin blocks the allocator would otherwise reuse.  So the cache
    // stays on but gives up per operator after a few misses: the loss is then
    // a few tens of microseconds once, not on every call.
    static constexpr int kCacheMissBudget = 4;
    const char* name_;
    void* get_workspace_ = nullptr;
    void* execute_ = nullptr;
    bool cacheable_ = false;
    mutable std::atomic<int> cache_misses_{0};
};

// The extents an operator wrote into an output descriptor.  Dynamic-output
// operators decide them during execution, so read this after a synchronized
// launch (``OpApi::run_dynamic``) and describe the result with them.
std::vector<int64_t> view_shape_of(const aclTensor* tensor);

} // namespace npu
} // namespace tensorplay
