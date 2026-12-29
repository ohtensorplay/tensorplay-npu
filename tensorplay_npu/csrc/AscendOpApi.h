#pragma once

// Next-gen aclnn launch plumbing:
// - Zero-alloc inline-storage AclArgs with slab pooling
// - Thread-local pre-reserved executor cache key buffer
// - Lock-free ring-buffer TaskQueue with zero-heap LaunchTask packets
// - Capture-aware execution for native CANN 9.2 ACLGraph (aclmdlRI)

#include <acl/acl.h>
#include <aclnn/acl_meta.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include "AscendAllocator.h"
#include "AscendRuntime.h"
#include "Exception.h"
#include "Scalar.h"
#include "Tensor.h"

namespace tensorplay {
namespace npu {

constexpr int kMaxAclDims = 8;

namespace detail {
struct AclArgsImpl;
void retain_acl_args_impl(AclArgsImpl* impl) noexcept;
void release_acl_args_impl(AclArgsImpl* impl) noexcept;
} // namespace detail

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
    detail::AclArgsImpl* owner = nullptr;
    // Optional custom lifetime guard for manually constructed descriptors
    // outside AclArgs (null on the fast path, zero atomic refcount cost).
    std::shared_ptr<void> keep;
    operator aclTensor*() const { return ptr; }
};

struct AclScalarRef {
    aclScalar* ptr = nullptr;
    uint64_t bits = 0;
    DType dtype = DType::Float32;
    detail::AclArgsImpl* owner = nullptr;
    operator aclScalar*() const { return ptr; }
};

struct AclIntArrayRef {
    aclIntArray* ptr = nullptr;
    const int64_t* values = nullptr;
    int64_t size = 0;
    detail::AclArgsImpl* owner = nullptr;
    operator aclIntArray*() const { return ptr; }
};

struct AclBoolArrayRef {
    aclBoolArray* ptr = nullptr;
    const bool* values = nullptr;
    int64_t size = 0;
    detail::AclArgsImpl* owner = nullptr;
    operator aclBoolArray*() const { return ptr; }
};

struct AclTensorListRef {
    aclTensorList* ptr = nullptr;
    const AclTensorRef* tensors = nullptr;
    int64_t size = 0;
    detail::AclArgsImpl* owner = nullptr;
    operator aclTensorList*() const { return ptr; }
};

struct AclScalarListRef {
    aclScalarList* ptr = nullptr;
    const AclScalarRef* scalars = nullptr;
    int64_t size = 0;
    detail::AclArgsImpl* owner = nullptr;
    operator aclScalarList*() const { return ptr; }
};

struct AclMaybeTensorRef {
    AclTensorRef tensor;
    bool defined = false;
    operator aclTensor*() const { return defined ? tensor.ptr : nullptr; }
};

struct AclMaybeScalarRef {
    AclScalarRef scalar;
    bool defined = false;
    operator aclScalar*() const { return defined ? scalar.ptr : nullptr; }
};

// Owns the acl descriptors created for one launch (backed by a pooled
// inline-storage impl to avoid per-op heap allocations).
class AclArgs {
public:
    AclArgs();
    AclArgs(const AclArgs&) = delete;
    AclArgs& operator=(const AclArgs&) = delete;
    ~AclArgs();

    AclTensorRef tensor(const Tensor& t);
    AclTensorRef tensor_format(const Tensor& t, aclFormat format);
    AclTensorRef tensor_0d(const Tensor& t);
    AclMaybeTensorRef maybe_tensor(const std::optional<Tensor>& t);
    AclScalarRef scalar(const Scalar& value, DType dtype);
    AclMaybeScalarRef maybe_scalar(const std::optional<Scalar>& value, DType dtype);
    AclIntArrayRef ints(const std::vector<int64_t>& values);
    AclBoolArrayRef bools(const std::vector<bool>& values);
    AclTensorListRef tensor_list(const std::vector<Tensor>& tensors);
    AclScalarListRef scalar_list(const std::vector<Scalar>& values, DType dtype);

private:
    AclTensorRef make_tensor(const Tensor& t, aclFormat format);
    detail::AclArgsImpl* impl_ = nullptr;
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

// Collect unique AclArgsImpl owners referenced by an op's arguments so the
// async worker retains descriptors until Phase 2 completes (typically 1 ptr).
struct OwnerBag {
    static constexpr uint8_t kMaxInline = 4;
    AclArgsImpl* items[kMaxInline] = {};
    uint8_t count = 0;
    bool overflow = false;

    void add(AclArgsImpl* ptr) noexcept {
        if (ptr == nullptr) return;
        for (uint8_t i = 0; i < count; ++i) {
            if (items[i] == ptr) return;
        }
        if (count < kMaxInline) {
            items[count++] = ptr;
        } else {
            overflow = true;
        }
    }
};

template <typename A>
inline void collect_owner(OwnerBag&, const A&) noexcept {}
inline void collect_owner(OwnerBag& bag, const AclTensorRef& t) noexcept {
    bag.add(t.owner);
    if (t.keep != nullptr) [[unlikely]] bag.overflow = true;
}
inline void collect_owner(OwnerBag& bag, const AclScalarRef& s) noexcept { bag.add(s.owner); }
inline void collect_owner(OwnerBag& bag, const AclIntArrayRef& a) noexcept { bag.add(a.owner); }
inline void collect_owner(OwnerBag& bag, const AclBoolArrayRef& a) noexcept { bag.add(a.owner); }
inline void collect_owner(OwnerBag& bag, const AclTensorListRef& l) noexcept { bag.add(l.owner); }
inline void collect_owner(OwnerBag& bag, const AclScalarListRef& l) noexcept { bag.add(l.owner); }
inline void collect_owner(OwnerBag& bag, const AclMaybeTensorRef& t) noexcept {
    if (t.defined) bag.add(t.tensor.owner);
}
inline void collect_owner(OwnerBag& bag, const AclMaybeScalarRef& s) noexcept {
    if (s.defined) bag.add(s.scalar.owner);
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

inline void append_arg(std::string& buf, const AclTensorRef& t) {
    if (t.ptr == nullptr) {
        buf.append(",", 1);
        return;
    }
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
inline void append_arg(std::string& buf, const AclTensorListRef& l) {
    for (int64_t i = 0; i < l.size; ++i) append_arg(buf, l.tensors[i]);
    buf.append(reinterpret_cast<const char*>(&l.size), sizeof(l.size));
}
inline void append_arg(std::string& buf, const AclScalarListRef& l) {
    for (int64_t i = 0; i < l.size; ++i) append_arg(buf, l.scalars[i]);
    buf.append(reinterpret_cast<const char*>(&l.size), sizeof(l.size));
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
inline void append_arg(std::string& buf, float v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void append_arg(std::string& buf, aclDataType v) {
    append_arg(buf, static_cast<uint64_t>(v));
}
inline void append_arg(std::string& buf, int8_t v) {
    buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void append_arg(std::string& buf, const char* v) {
    if (v != nullptr) buf.append(v);
    buf.push_back('\0');
}
template <typename... A>
inline void append_args(std::string& buf, const A&... args) {
    (append_arg(buf, args), ...);
}

struct ExecCacheApi {
    void (*init)() = nullptr;
    void (*uninit)() = nullptr;
    void (*set_key)(const uint8_t*, size_t) = nullptr;
    aclOpExecutor* (*find)(const uint8_t*, size_t, uint64_t*) = nullptr;
    bool (*usable)(const char*) = nullptr;
    void (*add_tensor_addr)(void*) = nullptr;
};

const ExecCacheApi& exec_cache_api();

template <typename A>
inline void note_tensor_addr(const ExecCacheApi&, const A&) {}
inline void note_tensor_addr(const ExecCacheApi& cache, const AclTensorRef& t) {
    if (t.ptr != nullptr) cache.add_tensor_addr(t.storage);
}
inline void note_tensor_addr(const ExecCacheApi& cache, const AclMaybeTensorRef& t) {
    if (t.defined && t.tensor.ptr != nullptr) cache.add_tensor_addr(t.tensor.storage);
}
inline void note_tensor_addr(const ExecCacheApi& cache, const AclTensorListRef& l) {
    for (int64_t i = 0; i < l.size; ++i) {
        if (l.tensors[i].ptr != nullptr) cache.add_tensor_addr(l.tensors[i].storage);
    }
}
template <typename... A>
inline void note_tensor_addrs(const ExecCacheApi& cache, A... args) {
    (note_tensor_addr(cache, args), ...);
}

// Clearable per-(device, stream) device scratch reused by non-capturing launches.
void* workspace_for_fast(int index, aclrtStream stream, uint64_t nbytes);
void* workspace_for(int index, aclrtStream stream, uint64_t nbytes);
bool has_op_workspaces(int index) noexcept;
void release_op_workspaces(int index);
void release_op_workspace_for_stream(int index, aclrtStream stream);

inline const char* acl_error() {
    const char* message = aclGetRecentErrMsg();
    return message != nullptr ? message : "(no runtime message)";
}

inline void cpu_pause() noexcept {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Serializes CANN libopapi / libnnopbase OpExecCache access across concurrent
// multi-device host threads and TaskQueue workers (leaf lock; never held across
// stream/device synchronization, TaskQueue::wait, or allocator calls).
inline std::mutex& opapi_mutex() {
    static auto* mu = new std::mutex();
    return *mu;
}

// Ultra-low-overhead per-device launch worker backed by a fixed-size ring
// buffer.  Hotpath Phase-2 launches enqueue a compact 128B LaunchTask with
// zero heap allocation, zero mutex lock, and zero futex syscall while the
// worker is active.
class TaskQueue {
public:
    struct LaunchTask {
        enum class Kind : uint8_t { Empty = 0, AclnnLaunch = 1, GenericFn = 2 };
        Kind kind = Kind::Empty;
        uint8_t owner_count = 0;
        int index = 0;
        void* execute = nullptr;
        const char* name = nullptr;
        void* workspace = nullptr;
        uint64_t workspace_size = 0;
        aclOpExecutor* executor = nullptr;
        aclrtStream stream = nullptr;
        AclArgsImpl* owners[OwnerBag::kMaxInline] = {};
        std::function<void()>* generic_fn = nullptr;
    };

    static TaskQueue& get() {
        static TaskQueue* queue = new TaskQueue;
        return *queue;
    }

    // Zero-alloc fast path for Phase-2 aclnn launches.
    void enqueue_launch(int index, const LaunchTask& task) {
        Slot& slot = slot_at(index);
        if (slot.has_error.load(std::memory_order_acquire)) [[unlikely]] {
            rethrow_error(slot);
        }
        if (!slot.worker_started.load(std::memory_order_acquire)) [[unlikely]] {
            start_worker(slot, index);
        }
        touch_thread_exit_drain(index);
        push_ring(slot, task);
    }

    // Generic callable enqueue (cold path).
    void enqueue(int index, std::function<void()> fn) {
        LaunchTask task;
        task.kind = LaunchTask::Kind::GenericFn;
        task.index = index;
        task.generic_fn = new std::function<void()>(std::move(fn));
        enqueue_launch(index, task);
    }

    static bool idle(int index) {
        const Slot& slot = slot_at(index);
        return slot.completed.load(std::memory_order_acquire) ==
               slot.tail.load(std::memory_order_acquire);
    }

    // Noexcept drain: waits until all tasks submitted prior to this call finish.
    void wait(int index) {
        Slot& slot = slot_at(index);
        if (!slot.worker_started.load(std::memory_order_acquire)) return;
        if (slot.worker_id == std::this_thread::get_id()) return;
        const uint64_t target = slot.tail.load(std::memory_order_acquire);
        if (slot.completed.load(std::memory_order_acquire) >= target) return;
        for (int spins = 0; spins < kDrainSpinBudget; ++spins) {
            if (slot.completed.load(std::memory_order_acquire) >= target) return;
            cpu_pause();
        }
        slot.drain_waiters.fetch_add(1, std::memory_order_seq_cst);
        {
            std::unique_lock<std::mutex> lock(slot.drain_mu);
            slot.drain_cv.wait(lock, [&] {
                return slot.completed.load(std::memory_order_acquire) >= target;
            });
        }
        slot.drain_waiters.fetch_sub(1, std::memory_order_release);
    }

    // Waits and rethrows the first deferred launch exception, if any.
    void drain(int index) {
        wait(index);
        Slot& slot = slot_at(index);
        if (slot.has_error.load(std::memory_order_acquire)) [[unlikely]] {
            rethrow_error(slot);
        }
    }

private:
    // Drain any TaskQueue slots this thread pushed to BEFORE thread exit tears
    // down CANN libopapi's thread-local executor cache (C++ LIFO TLS teardown
    // guarantees this runs strictly before libopapi's earlier TLS destructors).
    struct ThreadExitDrainGuard {
        uint64_t mask = 0;
        ~ThreadExitDrainGuard() {
            for (int i = 0; i < 64; ++i) {
                if (mask & (uint64_t(1) << i)) {
                    TaskQueue::get().wait(i);
                }
            }
        }
    };

    static void touch_thread_exit_drain(int index) noexcept {
        thread_local ThreadExitDrainGuard guard;
        if (index >= 0 && index < 64) {
            guard.mask |= (uint64_t(1) << index);
        }
    }

    static constexpr int kSlotCount = 64;
    static constexpr size_t kRingCapacity = 16384;
    static constexpr size_t kRingMask = kRingCapacity - 1;
    // Spin budget on aarch64 yield (~few tens of microseconds) to avoid futex
    // sleep/wake between back-to-back eager launches.
    static constexpr int kWorkerSpinBudget = 20000;
    static constexpr int kDrainSpinBudget = 4000;

    struct Slot {
        alignas(64) std::atomic<uint64_t> tail{0};
        alignas(64) std::atomic<uint64_t> head{0};
        alignas(64) std::atomic<uint64_t> completed{0};
        alignas(64) std::atomic<bool> sleeping{false};
        alignas(64) std::atomic<uint32_t> drain_waiters{0};
        alignas(64) std::atomic<bool> has_error{false};
        alignas(64) std::atomic<bool> worker_started{false};
        alignas(64) std::atomic_flag producer_lock = ATOMIC_FLAG_INIT;

        LaunchTask* ring = nullptr;
        std::thread worker;
        std::thread::id worker_id{};
        std::mutex start_mu;
        std::mutex sleep_mu;
        std::condition_variable sleep_cv;
        std::mutex drain_mu;
        std::condition_variable drain_cv;
        std::mutex error_mu;
        std::exception_ptr error;
    };

    static void rethrow_error(Slot& slot) {
        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> lock(slot.error_mu);
            err = slot.error;
            slot.error = nullptr;
            slot.has_error.store(false, std::memory_order_release);
        }
        if (err) std::rethrow_exception(err);
    }

    static Slot& slot_at(int index) {
        static Slot* slots = new Slot[kSlotCount];
        adopt_process(slots);
        TP_CHECK(index >= 0 && index < kSlotCount, "task queue index ", index, " out of range");
        return slots[index];
    }

    static void adopt_process(Slot* slots) {
        static std::atomic<int> seen{0};
        const int pid = static_cast<int>(::getpid());
        const int recorded = seen.load(std::memory_order_acquire);
        if (recorded == pid) [[likely]] return;
        if (recorded != 0) {
            for (int i = 0; i < kSlotCount; ++i) {
                Slot& slot = slots[i];
                new (&slot.worker) std::thread();
                slot.worker_id = std::thread::id{};
                new (&slot.start_mu) std::mutex();
                new (&slot.sleep_mu) std::mutex();
                new (&slot.sleep_cv) std::condition_variable();
                new (&slot.drain_mu) std::mutex();
                new (&slot.drain_cv) std::condition_variable();
                new (&slot.error_mu) std::mutex();
                slot.error = nullptr;
                slot.ring = nullptr;
                slot.tail.store(0, std::memory_order_relaxed);
                slot.head.store(0, std::memory_order_relaxed);
                slot.completed.store(0, std::memory_order_relaxed);
                slot.sleeping.store(false, std::memory_order_relaxed);
                slot.drain_waiters.store(0, std::memory_order_relaxed);
                slot.has_error.store(false, std::memory_order_relaxed);
                slot.worker_started.store(false, std::memory_order_relaxed);
                slot.producer_lock.clear(std::memory_order_relaxed);
            }
        }
        seen.store(pid, std::memory_order_release);
    }

    static void start_worker(Slot& slot, int index) {
        std::lock_guard<std::mutex> lock(slot.start_mu);
        if (slot.worker_started.load(std::memory_order_relaxed)) return;
        if (slot.ring == nullptr) {
            slot.ring = new LaunchTask[kRingCapacity];
        }
        slot.worker = std::thread([index] { TaskQueue::get().work(index); });
        slot.worker_id = slot.worker.get_id();
        slot.worker_started.store(true, std::memory_order_release);
    }

    static void push_ring(Slot& slot, const LaunchTask& task) {
        while (slot.producer_lock.test_and_set(std::memory_order_acquire)) {
            cpu_pause();
        }
        const uint64_t t = slot.tail.load(std::memory_order_relaxed);
        while (t - slot.head.load(std::memory_order_acquire) >= kRingCapacity) {
            cpu_pause();
        }
        slot.ring[t & kRingMask] = task;
        slot.tail.store(t + 1, std::memory_order_seq_cst);
        slot.producer_lock.clear(std::memory_order_release);

        if (slot.sleeping.load(std::memory_order_seq_cst)) [[unlikely]] {
            std::lock_guard<std::mutex> lk(slot.sleep_mu);
            slot.sleep_cv.notify_one();
        }
    }

    static void execute_task(const LaunchTask& task) {
        if (task.kind == LaunchTask::Kind::AclnnLaunch) {
            std::lock_guard<std::mutex> op_lock(opapi_mutex());
            DeviceGuard guard(task.index);
            using Phase2 = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
            const aclnnStatus status = reinterpret_cast<Phase2>(task.execute)(
                task.workspace, task.workspace_size, task.executor, task.stream);
            TP_CHECK(status == ACL_SUCCESS, "aclnn ", task.name, " failed: ", acl_error());
        } else if (task.kind == LaunchTask::Kind::GenericFn && task.generic_fn != nullptr) {
            (*task.generic_fn)();
        }
    }

    static void release_task(LaunchTask& task) noexcept {
        for (uint8_t i = 0; i < task.owner_count; ++i) {
            release_acl_args_impl(task.owners[i]);
            task.owners[i] = nullptr;
        }
        task.owner_count = 0;
        if (task.generic_fn != nullptr) {
            delete task.generic_fn;
            task.generic_fn = nullptr;
        }
    }

    void work(int index) {
        Slot& slot = slot_at(index);
        uint64_t h = slot.head.load(std::memory_order_relaxed);
        for (;;) {
            uint64_t t = slot.tail.load(std::memory_order_acquire);
            if (h == t) {
                int spins = 0;
                while ((t = slot.tail.load(std::memory_order_acquire)) == h &&
                       spins < kWorkerSpinBudget) {
                    ++spins;
                    cpu_pause();
                }
                if (h == t) {
                    std::unique_lock<std::mutex> lk(slot.sleep_mu);
                    slot.sleeping.store(true, std::memory_order_seq_cst);
                    t = slot.tail.load(std::memory_order_seq_cst);
                    if (h == t) {
                        slot.sleep_cv.wait(lk, [&] {
                            return slot.tail.load(std::memory_order_acquire) != h;
                        });
                    }
                    slot.sleeping.store(false, std::memory_order_release);
                    continue;
                }
            }
            while (h != t) {
                LaunchTask task = slot.ring[h & kRingMask];
                slot.ring[h & kRingMask].kind = LaunchTask::Kind::Empty;
                ++h;
                slot.head.store(h, std::memory_order_release);
                try {
                    execute_task(task);
                } catch (...) {
                    std::lock_guard<std::mutex> err_lk(slot.error_mu);
                    if (!slot.error) {
                        slot.error = std::current_exception();
                        slot.has_error.store(true, std::memory_order_release);
                    }
                }
                release_task(task);
                slot.completed.store(h, std::memory_order_seq_cst);
                if (slot.drain_waiters.load(std::memory_order_seq_cst) > 0) [[unlikely]] {
                    std::lock_guard<std::mutex> dlk(slot.drain_mu);
                    slot.drain_cv.notify_all();
                }
            }
        }
    }
};

// The pipeline is on by default; ``TP_NPU_PIPELINE=0`` forces synchronous launches.
inline bool pipeline_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("TP_NPU_PIPELINE");
        return env == nullptr || env[0] != '0';
    }();
    return enabled;
}

// Cache executors even when workspace_size != 0 on CANN 9.2+ (the workspace
// pointer is supplied dynamically at Phase 2 and per-stream scratch drains on
// growth).  Set ``TP_NPU_CACHE_WORKSPACE=0`` to disable.
inline bool cache_workspace_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("TP_NPU_CACHE_WORKSPACE");
        return env == nullptr || env[0] != '0';
    }();
    return enabled;
}

// Detect when >= 2 host threads dispatch NPU ops (e.g. 2-thread 1F1B).
// Single-threaded workloads keep the lock-free TaskQueue async launch pipeline;
// multi-threaded workloads run Phase 1 + Phase 2 atomically under opapi_mutex()
// on the caller thread (still 100% async on the NPU stream!) so CANN libnnopbase
// OpExecCache can never evict an executor while another thread's TaskQueue runs it.
inline bool is_multithread_dispatch() {
    static std::atomic<bool> multithread_seen{false};
    if (multithread_seen.load(std::memory_order_acquire)) [[unlikely]] return true;

    static std::atomic<uintptr_t> owner_tid{0};
    thread_local const uintptr_t self_tid =
        static_cast<uintptr_t>(std::hash<std::thread::id>{}(std::this_thread::get_id())) | 1u;
    const uintptr_t cur = owner_tid.load(std::memory_order_relaxed);
    if (cur == self_tid) [[likely]] return false;
    uintptr_t expected = 0;
    if (cur == 0 &&
        owner_tid.compare_exchange_strong(expected, self_tid, std::memory_order_acq_rel)) {
        return false;
    }
    if (expected == self_tid) return false;

    static std::mutex mt_init_mu;
    std::lock_guard<std::mutex> lk(mt_init_mu);
    if (!multithread_seen.load(std::memory_order_relaxed)) {
        multithread_seen.store(true, std::memory_order_release);
        const int ndev = device_count();
        for (int d = 0; d < ndev; ++d) {
            TaskQueue::get().wait(d);
        }
    }
    return true;
}

inline bool exec_cache_enabled_for_current_thread() {
    static const int env_mode = [] {
        const char* env = std::getenv("TP_NPU_EXEC_CACHE");
        if (env == nullptr || env[0] == '\0') return -1;
        return env[0] == '0' ? 0 : 1;
    }();
    if (env_mode == 0) return false;
    return true;
}

inline uint64_t splitmix64_step(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// CANN's PTA executor cache rejects keys larger than 4 KiB (hitting multi-tensor
// ops such as aclnnFusedAdamw and aclnnForeach* when N > ~11..30).  When a key
// exceeds 3800 bytes, fold it into a collision-proof 256-bit digest keyed with
// the op name and original byte length (~60 bytes total).
inline void compact_cache_key_if_needed(std::string& buf, const char* name) {
    static constexpr size_t kMaxRawKeyBytes = 3800;
    if (buf.size() <= kMaxRawKeyBytes) [[likely]] return;
    const uint64_t orig_len = static_cast<uint64_t>(buf.size());
    uint64_t h0 = 0x243f6a8885a308d3ull ^ orig_len;
    uint64_t h1 = 0x13198a2e03707344ull ^ (orig_len * 0x9e3779b97f4a7c15ull);
    uint64_t h2 = 0xa4093822299f31d0ull ^ (orig_len * 0xbf58476d1ce4e5b9ull);
    uint64_t h3 = 0x082efa98ec4e6c89ull ^ (orig_len * 0x94d049bb133111ebull);
    const unsigned char* p = reinterpret_cast<const unsigned char*>(buf.data());
    size_t i = 0;
    for (; i + 8 <= buf.size(); i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, sizeof(w));
        h0 = splitmix64_step(h0 ^ w);
        h1 = splitmix64_step(h1 ^ (w * 0x9e3779b97f4a7c15ull));
        h2 = splitmix64_step(h2 ^ ((w << 17) | (w >> 47)));
        h3 = splitmix64_step(h3 ^ ((w << 31) | (w >> 33)));
    }
    if (i < buf.size()) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, buf.size() - i);
        h0 = splitmix64_step(h0 ^ tail);
        h1 = splitmix64_step(h1 ^ (tail * 0x9e3779b97f4a7c15ull));
        h2 = splitmix64_step(h2 ^ ((tail << 17) | (tail >> 47)));
        h3 = splitmix64_step(h3 ^ ((tail << 31) | (tail >> 33)));
    }
    // Final cross-lane avalanche.
    h0 = splitmix64_step(h0 ^ h2);
    h1 = splitmix64_step(h1 ^ h3);
    h2 = splitmix64_step(h2 ^ h1);
    h3 = splitmix64_step(h3 ^ h0);

    buf.clear();
    buf.append(name);
    buf.push_back('\0');
    buf.push_back(static_cast<char>(0xFF));
    buf.append(reinterpret_cast<const char*>(&orig_len), sizeof(orig_len));
    buf.append(reinterpret_cast<const char*>(&h0), sizeof(h0));
    buf.append(reinterpret_cast<const char*>(&h1), sizeof(h1));
    buf.append(reinterpret_cast<const char*>(&h2), sizeof(h2));
    buf.append(reinterpret_cast<const char*>(&h3), sizeof(h3));
}

// Opt-in launch tracing (TP_NPU_TRACE=1).
inline bool trace_enabled() {
    static const bool on = std::getenv("TP_NPU_TRACE") != nullptr;
    return on;
}
inline void trace_now(timespec* ts) { clock_gettime(CLOCK_MONOTONIC, ts); }
inline double trace_us(const timespec& a, const timespec& b) {
    return static_cast<double>(b.tv_sec - a.tv_sec) * 1e6 +
           static_cast<double>(b.tv_nsec - a.tv_nsec) / 1e3;
}

// Thread-local pre-reserved buffer for executor-cache lookup keys.
inline std::string& tls_cache_key_buf() {
    thread_local std::string buf = [] {
        std::string s;
        s.reserve(512);
        return s;
    }();
    buf.clear();
    return buf;
}

} // namespace detail

// One aclnn operator, resolved from the operator library on first use.
class OpApi {
public:
    explicit OpApi(const char* name);

    bool valid() const { return get_workspace_ != nullptr && execute_ != nullptr; }

    template <typename... A>
    void run(int index, A... args) const {
        const aclrtStream stream = npu::stream(index);
        const bool capturing = npu::is_stream_capturing(index, stream);
        if (!capturing && detail::is_multithread_dispatch()) [[unlikely]] {
            run_atomic_mt(index, stream, args...);
            return;
        }
        const PreparedLaunch prepared = prepare_launch(index, stream, capturing, args...);
        if (!capturing && detail::pipeline_enabled()) {
            detail::OwnerBag owners;
            (detail::collect_owner(owners, args), ...);
            if (!owners.overflow && !prepared.trace) [[likely]] {
                for (uint8_t i = 0; i < owners.count; ++i) {
                    detail::retain_acl_args_impl(owners.items[i]);
                }
                detail::TaskQueue::LaunchTask task;
                task.kind = detail::TaskQueue::LaunchTask::Kind::AclnnLaunch;
                task.index = index;
                task.execute = execute_;
                task.name = name_;
                task.workspace = prepared.workspace;
                task.workspace_size = prepared.workspace_size;
                task.executor = prepared.executor;
                task.stream = stream;
                task.owner_count = owners.count;
                for (uint8_t i = 0; i < owners.count; ++i) {
                    task.owners[i] = owners.items[i];
                }
                detail::TaskQueue::get().enqueue_launch(index, task);
                return;
            }
            detail::TaskQueue::get().drain(index);
        }
        execute_body(index, stream, prepared);
        if (prepared.capture_workspace != nullptr) {
            raw_delete(prepared.capture_workspace);
        }
    }

    // Multi-thread safe atomic Phase-1 + Phase-2 launch: executes under a single
    // opapi_mutex() hold so CANN libnnopbase OpExecCache cannot evict/mutate an
    // executor between workspace query and stream submission, while keeping NPU
    // stream execution 100% asynchronous across devices.
    template <typename... A>
    void run_atomic_mt(int index, aclrtStream stream, A... args) const {
        if (!detail::TaskQueue::idle(index)) {
            detail::TaskQueue::get().drain(index);
        }
        const detail::ExecCacheApi& cache = detail::exec_cache_api();
        const bool allow_ws_cache = detail::cache_workspace_enabled();
        const bool cacheable =
            cacheable_ && detail::exec_cache_enabled_for_current_thread() &&
            (allow_ws_cache || !needs_workspace_.load(std::memory_order_relaxed)) &&
            (ever_hit_.load(std::memory_order_relaxed) ||
             cache_misses_.load(std::memory_order_relaxed) < kUnprovenMissBudget) &&
            cache.find != nullptr && cache.init != nullptr &&
            cache.set_key != nullptr && cache.add_tensor_addr != nullptr;

        for (int attempt = 0; attempt < 2; ++attempt) {
            uint64_t workspace_size = 0;
            aclOpExecutor* executor = nullptr;
            void* workspace = nullptr;
            bool need_grow = false;
            {
                std::lock_guard<std::mutex> op_lock(detail::opapi_mutex());
                DeviceGuard guard(index);
                bool cache_live = false;
                if (cacheable) {
                    cache.init();
                    cache_live = true;
                    if (cache.usable != nullptr) cache.usable(name_);
                    std::string& cache_buf = detail::tls_cache_key_buf();
                    cache_buf.append(name_);
                    detail::append_args(cache_buf, args...);
                    detail::append_arg(cache_buf, static_cast<uint64_t>(index));
                    detail::append_arg(cache_buf,
                                       static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream)));
                    detail::compact_cache_key_if_needed(cache_buf, name_);
                    detail::note_tensor_addrs(cache, args...);
                    cache.set_key(reinterpret_cast<const uint8_t*>(cache_buf.data()),
                                  cache_buf.size());
                    executor = cache.find(reinterpret_cast<const uint8_t*>(cache_buf.data()),
                                          cache_buf.size(), &workspace_size);
                    if (executor != nullptr && workspace_size != 0 && !allow_ws_cache) {
                        executor = nullptr;
                    }
                }
                if (cacheable) {
                    if (executor != nullptr) {
                        if (!ever_hit_.load(std::memory_order_relaxed)) {
                            ever_hit_.store(true, std::memory_order_relaxed);
                        }
                    } else if (!ever_hit_.load(std::memory_order_relaxed)) {
                        cache_misses_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                struct MtRelease {
                    const detail::ExecCacheApi* cache;
                    bool live;
                    ~MtRelease() {
                        if (live) cache->uninit();
                    }
                } release{&cache, cache_live};

                if (executor == nullptr) {
                    using Phase1 = aclnnStatus (*)(typename detail::acl_arg<A>::type..., uint64_t*,
                                                   aclOpExecutor**);
                    const aclnnStatus status = reinterpret_cast<Phase1>(get_workspace_)(
                        detail::native_arg(args)..., &workspace_size, &executor);
                    TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_,
                             " workspace query failed: ", detail::acl_error());
                    TP_CHECK(executor != nullptr, "aclnn ", name_, " produced no executor");
                }
                if (workspace_size != 0) {
                    needs_workspace_.store(true, std::memory_order_relaxed);
                    workspace = detail::workspace_for_fast(index, stream, workspace_size);
                    if (workspace == nullptr) {
                        need_grow = true;
                    }
                }
                if (!need_grow) {
                    using Phase2 = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
                    const aclnnStatus status = reinterpret_cast<Phase2>(execute_)(
                        workspace, workspace_size, executor, stream);
                    TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_,
                             " failed: ", detail::acl_error());
                    return;
                }
            }
            // Grow stream workspace outside opapi_mutex, then retry Phase 1 + Phase 2.
            (void)detail::workspace_for(index, stream, workspace_size);
        }
        TP_CHECK(false, "aclnn ", name_, " failed to acquire stream workspace after retry");
    }

    struct PreparedLaunch {
        aclOpExecutor* executor = nullptr;
        uint64_t workspace_size = 0;
        void* workspace = nullptr;
        void* capture_workspace = nullptr;
        uint64_t key = 0;
        bool cacheable = false;
        bool cache_hit = false;
        bool trace = false;
        timespec t_start{}, t_hash{}, t_cache{}, t_phase1{};
    };

    template <typename... A>
    PreparedLaunch prepare_launch(int index, aclrtStream stream, bool capturing, A... args) const {
        const bool trace = detail::trace_enabled();
        timespec t_start{}, t_hash{}, t_cache{}, t_phase1{};
        if (trace) [[unlikely]] detail::trace_now(&t_start);
        DeviceGuard guard(index);
        uint64_t key = 0;
        if (trace) [[unlikely]] {
            key = 0xcbf29ce484222325ull;
            for (const char* p = name_; *p != '\0'; ++p) {
                detail::hash_mix(key, static_cast<unsigned char>(*p));
            }
            (detail::hash_arg(key, args), ...);
            detail::hash_mix(key, static_cast<uint64_t>(index));
            detail::hash_mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream)));
            detail::trace_now(&t_hash);
        }

        const detail::ExecCacheApi& cache = detail::exec_cache_api();
        const bool allow_ws_cache = detail::cache_workspace_enabled();
        const bool cacheable =
            !capturing && cacheable_ && detail::exec_cache_enabled_for_current_thread() &&
            (allow_ws_cache || !needs_workspace_.load(std::memory_order_relaxed)) &&
            (ever_hit_.load(std::memory_order_relaxed) ||
             cache_misses_.load(std::memory_order_relaxed) < kUnprovenMissBudget) &&
            cache.find != nullptr && cache.init != nullptr &&
            cache.set_key != nullptr && cache.add_tensor_addr != nullptr;
        uint64_t workspace_size = 0;
        aclOpExecutor* executor = nullptr;
        bool cache_hit = false;
        {
            std::lock_guard<std::mutex> op_lock(detail::opapi_mutex());
            bool cache_live = false;
            std::string* cache_buf_ptr = nullptr;
            if (cacheable) {
                cache.init();
                cache_live = true;
                if (cache.usable != nullptr) cache.usable(name_);
                std::string& cache_buf = detail::tls_cache_key_buf();
                cache_buf_ptr = &cache_buf;
                cache_buf.append(name_);
                detail::append_args(cache_buf, args...);
                detail::append_arg(cache_buf, static_cast<uint64_t>(index));
                detail::append_arg(cache_buf,
                                   static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream)));
                detail::compact_cache_key_if_needed(cache_buf, name_);
                detail::note_tensor_addrs(cache, args...);
                cache.set_key(reinterpret_cast<const uint8_t*>(cache_buf.data()), cache_buf.size());
                executor = cache.find(reinterpret_cast<const uint8_t*>(cache_buf.data()),
                                      cache_buf.size(), &workspace_size);
                if (executor != nullptr && workspace_size != 0 && !allow_ws_cache) {
                    executor = nullptr;
                }
            }
            if (trace) [[unlikely]] detail::trace_now(&t_cache);
            cache_hit = executor != nullptr;
            if (cacheable) {
                if (cache_hit) {
                    if (!ever_hit_.load(std::memory_order_relaxed)) {
                        ever_hit_.store(true, std::memory_order_relaxed);
                    }
                } else if (!ever_hit_.load(std::memory_order_relaxed)) {
                    cache_misses_.fetch_add(1, std::memory_order_relaxed);
                }
            }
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
                        if (buf != nullptr) {
                            uint64_t probe_ws = 0;
                            aclOpExecutor* probe =
                                cache->find(reinterpret_cast<const uint8_t*>(buf->data()),
                                            buf->size(), &probe_ws);
                            std::fprintf(stderr, "[TPTRACE]   post-uninit stored=%d probe_ws=%llu\n",
                                         probe != nullptr ? 1 : 0,
                                         static_cast<unsigned long long>(probe_ws));
                        }
                    }
                }
            } release{&cache, cache_live, trace, trace ? cache_buf_ptr : nullptr};

            if (executor == nullptr) {
                using Phase1 = aclnnStatus (*)(typename detail::acl_arg<A>::type..., uint64_t*,
                                               aclOpExecutor**);
                const aclnnStatus status = reinterpret_cast<Phase1>(get_workspace_)(
                    detail::native_arg(args)..., &workspace_size, &executor);
                TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_,
                         " workspace query failed: ", detail::acl_error());
                TP_CHECK(executor != nullptr, "aclnn ", name_, " produced no executor");
            }
            if (trace) [[unlikely]] detail::trace_now(&t_phase1);
        }
        if (workspace_size != 0) {
            needs_workspace_.store(true, std::memory_order_relaxed);
        }

        void* workspace = nullptr;
        void* capture_workspace = nullptr;
        if (workspace_size != 0) {
            if (capturing) {
                // Allocate workspace from the active graph MemPool so it never
                // synchronizes the device and stays valid across graph replays.
                workspace = raw_alloc(static_cast<size_t>(workspace_size), index);
                capture_workspace = workspace;
            } else {
                workspace = detail::workspace_for(index, stream, workspace_size);
            }
        }

        PreparedLaunch prepared;
        prepared.executor = executor;
        prepared.workspace_size = workspace_size;
        prepared.workspace = workspace;
        prepared.capture_workspace = capture_workspace;
        if (trace) [[unlikely]] {
            prepared.key = key;
            prepared.cacheable = cacheable;
            prepared.cache_hit = cache_hit;
            prepared.trace = true;
            prepared.t_start = t_start;
            prepared.t_hash = t_hash;
            prepared.t_cache = t_cache;
            prepared.t_phase1 = t_phase1;
        }
        return prepared;
    }

    void execute_body(int index, aclrtStream stream, const PreparedLaunch& prepared) const {
        DeviceGuard guard(index);
        timespec t_phase2{};
        if (prepared.trace) [[unlikely]] detail::trace_now(&t_phase2);
        using Phase2 = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
        aclnnStatus status = ACL_SUCCESS;
        {
            std::lock_guard<std::mutex> op_lock(detail::opapi_mutex());
            status = reinterpret_cast<Phase2>(execute_)(prepared.workspace,
                                                        prepared.workspace_size,
                                                        prepared.executor, stream);
        }
        TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_, " failed: ", detail::acl_error());
        if (prepared.trace) [[unlikely]] {
            static thread_local int printed = 0;
            static const int limit = [] {
                const char* env = std::getenv("TP_NPU_TRACE_LIMIT");
                return env != nullptr ? std::atoi(env) : 40;
            }();
            if (printed < limit) {
                std::fprintf(
                    stderr,
                    "[TPTRACE] %-22s ws=%p/%llu key=%016llx cacheable=%d hit=%d "
                    "phase2=%.2fus cache=%.2fus phase1=%.2fus hash=%.2fus\n",
                    name_, prepared.workspace,
                    static_cast<unsigned long long>(prepared.workspace_size),
                    static_cast<unsigned long long>(prepared.key), prepared.cacheable ? 1 : 0,
                    prepared.cache_hit ? 1 : 0,
                    detail::trace_us(prepared.t_phase1, t_phase2),
                    detail::trace_us(prepared.t_hash, prepared.t_cache),
                    detail::trace_us(prepared.t_cache, prepared.t_phase1),
                    detail::trace_us(prepared.t_start, prepared.t_hash));
                ++printed;
            }
        }
    }

    template <typename... A>
    void run_dynamic(int index, A... args) const {
        aclrtStream stream = npu::stream(index);
        TP_CHECK(!npu::is_stream_capturing(index, stream), "aclnn ", name_,
                 " is a data-dependent dynamic-shape op and cannot run during NPUGraph capture");
        detail::TaskQueue::get().drain(index);
        DeviceGuard guard(index);
        const detail::ExecCacheApi& cache = detail::exec_cache_api();
        const bool session = cache.init != nullptr && cache.uninit != nullptr;
        uint64_t workspace_size = 0;
        aclOpExecutor* executor = nullptr;
        {
            std::lock_guard<std::mutex> op_lock(detail::opapi_mutex());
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
            using Phase1 = aclnnStatus (*)(typename detail::acl_arg<A>::type..., uint64_t*,
                                           aclOpExecutor**);
            const aclnnStatus status = reinterpret_cast<Phase1>(get_workspace_)(
                detail::native_arg(args)..., &workspace_size, &executor);
            TP_CHECK(status == ACL_SUCCESS, "aclnn ", name_,
                     " workspace query failed: ", detail::acl_error());
            TP_CHECK(executor != nullptr, "aclnn ", name_, " produced no executor");
        }
        if (workspace_size != 0) {
            needs_workspace_.store(true, std::memory_order_relaxed);
        }
        void* workspace = workspace_size == 0
                              ? nullptr
                              : detail::workspace_for(index, stream, workspace_size);
        using Phase2 = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
        aclnnStatus exec_status = ACL_SUCCESS;
        {
            std::lock_guard<std::mutex> op_lock(detail::opapi_mutex());
            exec_status = reinterpret_cast<Phase2>(execute_)(workspace, workspace_size, executor,
                                                             stream);
        }
        TP_CHECK(exec_status == ACL_SUCCESS, "aclnn ", name_, " failed: ", detail::acl_error());
        synchronize(index);
    }

private:
    static constexpr int kUnprovenMissBudget = 512;
    const char* name_;
    void* get_workspace_ = nullptr;
    void* execute_ = nullptr;
    bool cacheable_ = false;
    mutable std::atomic<bool> ever_hit_{false};
    mutable std::atomic<int> cache_misses_{0};
    mutable std::atomic<bool> needs_workspace_{false};
};

std::vector<int64_t> view_shape_of(const aclTensor* tensor);

} // namespace npu
} // namespace tensorplay
