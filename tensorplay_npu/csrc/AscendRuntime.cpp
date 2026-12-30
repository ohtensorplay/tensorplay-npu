#include "AscendRuntime.h"

#include "AscendAllocator.h"
#include "AscendOpApi.h"
#include "AscendPinnedAllocator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>
#include <unistd.h>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace tensorplay {
namespace npu {

namespace {

constexpr int kMaxDevices = 64;

std::array<std::atomic<aclrtStream>, kMaxDevices> g_default_streams{};
std::mutex g_stream_lock;

// The stream each thread selected per device; a null entry means the
// device's default stream.
thread_local std::array<aclrtStream, kMaxDevices> t_current_streams{};

// Fast-path ACLGraph capture state: a single relaxed atomic check keeps the
// non-capturing eager hotpath free of driver calls and mutex locks.
std::atomic<int> g_active_captures{0};
std::mutex g_capture_lock;
std::unordered_set<aclrtStream> g_capturing_streams;

// Cached peer-to-peer capability and enablement matrices.
// 0 = unknown/not attempted, 1 = yes/enabled, -1 = no/failed.
std::array<std::array<std::atomic<int8_t>, kMaxDevices>, kMaxDevices> g_can_peer{};
std::array<std::array<std::atomic<int8_t>, kMaxDevices>, kMaxDevices> g_peer_enabled{};
std::mutex g_peer_lock;

// Bringing the runtime up is a process-wide, one-time step.  A process in
// which another library already did it answers with an error here; the
// runtime is usable either way.
void runtime_init() {
    static std::once_flag flag;
    std::call_once(flag, [] {
        (void)::setenv("THP_MEM_ALLOC_ENABLE", "1", 0);
#if defined(__GLIBC__)
        // Keep up to 128 MiB temporary host buffers (such as 64 MiB D2H
        // transfers plus alignment padding) in glibc's reusable THP heap
        // instead of cycling mmap/munmap + zero-page faults every call.
        constexpr int kMmapThreshold = 128 * 1024 * 1024;
        if (std::getenv("MALLOC_MMAP_THRESHOLD_") == nullptr) {
            (void)mallopt(M_MMAP_THRESHOLD, kMmapThreshold);
        }
        if (std::getenv("MALLOC_TRIM_THRESHOLD_") == nullptr) {
            (void)mallopt(M_TRIM_THRESHOLD, kMmapThreshold);
        }
#endif
        (void)aclInit(nullptr);
    });
}

// The device this thread is set to, as far as this backend knows.  The
// runtime keeps the same value per thread, so the cache saves a call per
// kernel.
int& thread_device() {
    thread_local int cached = -1;
    return cached;
}

void check_index(int index) {
    const int count = device_count();
    TP_CHECK(index >= 0 && index < count, "invalid NPU device index ", index, " (",
             count, " device(s) visible)");
}

} // namespace

void flush_launches(int index) {
    if (detail::TaskQueue::idle(index)) return;
    detail::TaskQueue::get().wait(index);
}

int device_count() noexcept {
    static const int count = [] {
        runtime_init();
        uint32_t n = 0;
        if (aclrtGetDeviceCount(&n) != ACL_SUCCESS) return 0;
        return static_cast<int>(n < kMaxDevices ? n : kMaxDevices);
    }();
    return count;
}

int current_device() {
    int& cached = thread_device();
    if (cached >= 0) return cached;
    runtime_init();
    int32_t device = 0;
    if (aclrtGetDevice(&device) != ACL_SUCCESS) {
        // A thread that has not used the device yet starts on device 0.
        (void)aclrtSetDevice(0);
        device = 0;
    }
    cached = device;
    return cached;
}

void set_device(int index) {
    check_index(index);
    int& cached = thread_device();
    if (cached == index) return;
    TP_ACL_CHECK(aclrtSetDevice(index));
    cached = index;
}

int index_of(const Device& device) {
    return device.index() < 0 ? current_device() : static_cast<int>(device.index());
}

DeviceGuard::DeviceGuard(int index) : previous_(current_device()), current_(index) {
    if (current_ != previous_) set_device(current_);
}

DeviceGuard::~DeviceGuard() {
    if (current_ != previous_) {
        aclrtSetDevice(previous_);
        thread_device() = previous_;
    }
}

ForceDeviceGuard::ForceDeviceGuard(int index) : previous_(current_device()), current_(index) {
    check_index(current_);
    int32_t actual = -1;
    if (aclrtGetDevice(&actual) != ACL_SUCCESS || actual != current_) {
        TP_ACL_CHECK(aclrtSetDevice(current_));
    }
    thread_device() = current_;
}

ForceDeviceGuard::~ForceDeviceGuard() {
    if (current_ != previous_) {
        (void)aclrtSetDevice(previous_);
        thread_device() = previous_;
    }
}

aclrtStream default_stream(int index) {
    check_index(index);
    aclrtStream s = g_default_streams[index].load(std::memory_order_acquire);
    if (s != nullptr) return s;
    std::lock_guard<std::mutex> lock(g_stream_lock);
    s = g_default_streams[index].load(std::memory_order_relaxed);
    if (s == nullptr) {
        DeviceGuard guard(index);
        TP_ACL_CHECK(aclrtCreateStream(&s));
        g_default_streams[index].store(s, std::memory_order_release);
    }
    return s;
}

aclrtStream current_stream(int index) {
    check_index(index);
    aclrtStream s = t_current_streams[index];
    return s != nullptr ? s : default_stream(index);
}

void set_current_stream(int index, aclrtStream value) {
    check_index(index);
    TP_CHECK(value != nullptr, "cannot select a null NPU stream");
    t_current_streams[index] = value;
}

aclrtStream create_stream(int index) {
    check_index(index);
    DeviceGuard guard(index);
    aclrtStream s = nullptr;
    TP_ACL_CHECK(aclrtCreateStream(&s));
    return s;
}

void destroy_stream(int index, aclrtStream value) {
    if (value == nullptr) return;
    check_index(index);
    flush_launches(index);
    DeviceGuard guard(index);
    // Synchronize the stream and detach it from device/pinned allocators
    // before destroying the handle so later tensor frees (e.g. during GC or
    // interpreter teardown) never call aclrtRecordEvent on a destroyed stream.
    (void)aclrtSynchronizeStream(value);
    on_stream_destroyed(index, value);
    on_pinned_stream_destroyed(index, value);
    if (t_current_streams[index] == value) {
        t_current_streams[index] = nullptr;
    }
    TP_ACL_CHECK(aclrtDestroyStream(value));
}

bool stream_query(int index, aclrtStream value) {
    check_index(index);
    flush_launches(index);
    DeviceGuard guard(index);
    aclrtStreamStatus status = ACL_STREAM_STATUS_COMPLETE;
    TP_ACL_CHECK(aclrtStreamQuery(value, &status));
    return status == ACL_STREAM_STATUS_COMPLETE;
}

void stream_synchronize(int index, aclrtStream value) {
    if (has_pending_p2p()) [[unlikely]] {
        wait_all_p2p_to_device(index);
    }
    // Queued launches must reach the stream before the host waits on it.
    detail::TaskQueue::get().drain(index);
    check_index(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtSynchronizeStream(value));
}

void stream_wait_event(int index, aclrtStream value, uint64_t event) {
    if (event == 0) return;
    check_index(index);
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtStreamWaitEvent(value, reinterpret_cast<aclrtEvent>(event)));
}

aclrtStream stream(int index) { return current_stream(index); }

void synchronize(int index) {
    if (has_pending_p2p()) [[unlikely]] {
        wait_all_p2p_to_device(index);
    }
    // Queued launches must have run before the device-level sync, otherwise
    // a host read would race the worker thread still setting the stream up.
    detail::TaskQueue::get().drain(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtSynchronizeDevice());
}

bool is_any_stream_capturing() noexcept {
    return g_active_captures.load(std::memory_order_acquire) > 0;
}

void notify_capture_begin(int /*index*/, aclrtStream value) noexcept {
    {
        std::lock_guard<std::mutex> lock(g_capture_lock);
        g_capturing_streams.insert(value);
    }
    g_active_captures.fetch_add(1, std::memory_order_release);
}

void notify_capture_end(int /*index*/, aclrtStream value) noexcept {
    {
        std::lock_guard<std::mutex> lock(g_capture_lock);
        g_capturing_streams.erase(value);
    }
    const int prev = g_active_captures.fetch_sub(1, std::memory_order_acq_rel);
    if (prev <= 0) {
        g_active_captures.store(0, std::memory_order_release);
    }
}

bool is_stream_capturing(int index, aclrtStream value) {
    if (!is_any_stream_capturing()) return false;
    if (value == nullptr) return false;
    {
        std::lock_guard<std::mutex> lock(g_capture_lock);
        if (g_capturing_streams.find(value) != g_capturing_streams.end()) {
            return true;
        }
    }
    // Check driver state in case a stream joined capture via event dependency.
    DeviceGuard guard(index);
    aclmdlRICaptureStatus status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI model_ri = nullptr;
    if (aclmdlRICaptureGetInfo(value, &status, &model_ri) == ACL_SUCCESS) {
        return status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
    }
    return false;
}

bool is_current_stream_capturing(int index) {
    if (!is_any_stream_capturing()) return false;
    if (index < 0) index = current_device();
    return is_stream_capturing(index, current_stream(index));
}

RelaxedCaptureGuard::RelaxedCaptureGuard() {
    if (!is_any_stream_capturing()) return;
    aclmdlRICaptureMode mode = ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
    if (aclmdlRICaptureThreadExchangeMode(&mode) == ACL_SUCCESS) {
        prev_mode_ = mode;
        active_ = true;
    }
}

RelaxedCaptureGuard::~RelaxedCaptureGuard() {
    if (!active_) return;
    aclmdlRICaptureMode restore = prev_mode_;
    (void)aclmdlRICaptureThreadExchangeMode(&restore);
}

bool can_access_peer(int device, int peer_device) {
    if (device == peer_device) return true;
    const int count = device_count();
    if (device < 0 || device >= count || peer_device < 0 || peer_device >= count) {
        return false;
    }
    const int8_t cached = g_can_peer[device][peer_device].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    int32_t can_access = 0;
    const aclError ret = aclrtDeviceCanAccessPeer(&can_access, device, peer_device);
    const int8_t result = (ret == ACL_SUCCESS && can_access != 0) ? 1 : -1;
    g_can_peer[device][peer_device].store(result, std::memory_order_release);
    return result > 0;
}

bool enable_peer_access(int device, int peer_device) {
    if (device == peer_device) return true;
    const int count = device_count();
    if (device < 0 || device >= count || peer_device < 0 || peer_device >= count) {
        return false;
    }
    const int8_t cached = g_peer_enabled[device][peer_device].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    if (!can_access_peer(device, peer_device)) {
        g_peer_enabled[device][peer_device].store(-1, std::memory_order_release);
        return false;
    }
    std::lock_guard<std::mutex> lock(g_peer_lock);
    const int8_t again = g_peer_enabled[device][peer_device].load(std::memory_order_relaxed);
    if (again != 0) return again > 0;

    // Ensure peer device context is initialized before enabling P2P access.
    {
        DeviceGuard peer_guard(peer_device);
        (void)default_stream(peer_device);
    }
    DeviceGuard guard(device);
    int32_t status = 0;
    if (aclrtDevicePeerAccessStatus(device, peer_device, &status) == ACL_SUCCESS && status != 0) {
        g_peer_enabled[device][peer_device].store(1, std::memory_order_release);
        return true;
    }
    const aclError ret = aclrtDeviceEnablePeerAccess(peer_device, 0);
    if (ret == ACL_SUCCESS) {
        g_peer_enabled[device][peer_device].store(1, std::memory_order_release);
        return true;
    }
    // Re-check status in case another runtime layer already enabled P2P.
    status = 0;
    if (aclrtDevicePeerAccessStatus(device, peer_device, &status) == ACL_SUCCESS && status != 0) {
        g_peer_enabled[device][peer_device].store(1, std::memory_order_release);
        return true;
    }
    g_peer_enabled[device][peer_device].store(-1, std::memory_order_release);
    return false;
}

bool DeferredReady::is_complete() const noexcept {
    if (!submitted.load(std::memory_order_acquire)) return false;
    const uint64_t ev = event.load(std::memory_order_acquire);
    if (ev == 0) return true;
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    return aclrtQueryEventStatus(reinterpret_cast<aclrtEvent>(ev), &status) == ACL_SUCCESS &&
           status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
}

void DeferredReady::wait_submitted() {
    if (submitted.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [this] { return submitted.load(std::memory_order_acquire); });
}

void DeferredReady::wait_complete() {
    wait_submitted();
    const uint64_t ev = event.load(std::memory_order_acquire);
    if (ev != 0) {
        (void)aclrtSynchronizeEvent(reinterpret_cast<aclrtEvent>(ev));
    }
}

DeferredReady::~DeferredReady() {
    const uint64_t ev = event.load(std::memory_order_relaxed);
    if (ev != 0) {
        event_destroy(ev);
    }
}

namespace {

struct P2PTicket {
    int src_index = 0;
    int dst_index = 0;
    void* dst = nullptr;
    const void* src = nullptr;
    const void* dst_base = nullptr;
    size_t nbytes = 0;
    uint64_t src_ev = 0;
    uint64_t dst_ready_ev = 0;  // prior work on dst_stream before writing recycled dst block
    aclrtStream p2p_stream = nullptr;
    std::shared_ptr<DeferredReady> ready = std::make_shared<DeferredReady>();
    // Streams on dst_index that have already queued a wait on this ticket.
    std::vector<aclrtStream> waited_streams;

    ~P2PTicket() {
        if (src_ev != 0) event_destroy(src_ev);
        if (dst_ready_ev != 0) event_destroy(dst_ready_ev);
    }
};

struct P2PRelayChannel {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<P2PTicket>> queue;
    std::thread worker;
    bool started = false;
    int pid = 0;
};

struct PendingP2PDevice {
    std::mutex mu;
    std::vector<std::shared_ptr<P2PTicket>> tickets;
    std::atomic<aclrtStream> p2p_stream{nullptr};
    std::mutex stream_mu;
};

std::atomic<int64_t> g_active_p2p_count{0};

PendingP2PDevice& pending_p2p_dev(int dst_index) {
    static auto* table = new std::array<PendingP2PDevice, kMaxDevices>();
    return (*table)[static_cast<size_t>(dst_index)];
}

aclrtStream get_p2p_stream(int dst_index) {
    PendingP2PDevice& dev = pending_p2p_dev(dst_index);
    aclrtStream s = dev.p2p_stream.load(std::memory_order_acquire);
    if (s != nullptr) return s;
    std::lock_guard<std::mutex> lk(dev.stream_mu);
    s = dev.p2p_stream.load(std::memory_order_relaxed);
    if (s == nullptr) {
        ForceDeviceGuard guard(dst_index);
        TP_ACL_CHECK(aclrtCreateStream(&s));
        dev.p2p_stream.store(s, std::memory_order_release);
    }
    return s;
}

P2PRelayChannel& p2p_relay_channel(int src_index, int dst_index) {
    static auto* table = new std::array<std::array<P2PRelayChannel, 8>, 8>();
    const size_t si = static_cast<size_t>(src_index) & 7u;
    const size_t di = static_cast<size_t>(dst_index) & 7u;
    return (*table)[si][di];
}

void run_p2p_ticket(const std::shared_ptr<P2PTicket>& ticket) {
    // 1. Wait for source compute stream event to finish on src_index.
    if (ticket->src_ev != 0) {
        ForceDeviceGuard src_guard(ticket->src_index);
        const aclError ev_ret =
            aclrtSynchronizeEvent(reinterpret_cast<aclrtEvent>(ticket->src_ev));
        if (ev_ret != ACL_SUCCESS) {
            std::fprintf(stderr, "[TP-P2P] src sync event failed: %d (%s)\n",
                         static_cast<int>(ev_ret), aclGetRecentErrMsg());
        }
    }
    // 2. Ensure any prior work on dst_stream that may have used a recycled
    // CachingAllocator block at `dst` finishes before p2p_stream writes to it,
    // then execute direct HCCS P2P DMA on p2p_stream and sync p2p_stream
    // (~0.1ms for 20MB at 203 GB/s) so bytes physically land in dst HBM.
    {
        ForceDeviceGuard dst_guard(ticket->dst_index);
        if (ticket->dst_ready_ev != 0) {
            const aclError wret = aclrtStreamWaitEvent(
                ticket->p2p_stream, reinterpret_cast<aclrtEvent>(ticket->dst_ready_ev));
            if (wret != ACL_SUCCESS) {
                (void)aclrtSynchronizeEvent(reinterpret_cast<aclrtEvent>(ticket->dst_ready_ev));
            }
        }
        aclError ret = aclrtMemcpyAsync(ticket->dst, ticket->nbytes,
                                        const_cast<void*>(ticket->src), ticket->nbytes,
                                        ACL_MEMCPY_DEVICE_TO_DEVICE, ticket->p2p_stream);
        if (ret == ACL_SUCCESS) {
            ret = aclrtSynchronizeStream(ticket->p2p_stream);
        }
        if (ret != ACL_SUCCESS) {
            (void)aclrtSynchronizeStream(ticket->p2p_stream);
            ret = aclrtMemcpy(ticket->dst, ticket->nbytes, ticket->src, ticket->nbytes,
                              ACL_MEMCPY_DEVICE_TO_DEVICE);
        }
        if (ret != ACL_SUCCESS) {
            std::fprintf(stderr, "[TP-P2P] D2D copy %d->%d (%zu B) failed: %d (%s)\n",
                         ticket->src_index, ticket->dst_index, ticket->nbytes,
                         static_cast<int>(ret), aclGetRecentErrMsg());
        }
    }
    // 3. Publish physical completion to waiting compute TaskQueue and CachingAllocator.
    {
        std::lock_guard<std::mutex> lk(ticket->ready->mu);
        ticket->ready->submitted.store(true, std::memory_order_release);
    }
    ticket->ready->cv.notify_all();
}

void enqueue_p2p_relay(std::shared_ptr<P2PTicket> ticket) {
    const int src_index = ticket->src_index;
    const int dst_index = ticket->dst_index;
    P2PRelayChannel& ch = p2p_relay_channel(src_index, dst_index);
    const int cur_pid = static_cast<int>(::getpid());
    {
        std::lock_guard<std::mutex> lk(ch.mu);
        if (!ch.started || ch.pid != cur_pid) {
            ch.queue.clear();
            ch.pid = cur_pid;
            ch.started = true;
            ch.worker = std::thread([&ch]() {
                for (;;) {
                    std::shared_ptr<P2PTicket> next;
                    {
                        std::unique_lock<std::mutex> wlk(ch.mu);
                        ch.cv.wait(wlk, [&ch] { return !ch.queue.empty(); });
                        next = std::move(ch.queue.front());
                        ch.queue.pop_front();
                    }
                    run_p2p_ticket(next);
                }
            });
            ch.worker.detach();
        }
        ch.queue.push_back(std::move(ticket));
    }
    ch.cv.notify_one();
}

void prune_completed_tickets_locked(PendingP2PDevice& dev) {
    auto it = dev.tickets.begin();
    while (it != dev.tickets.end()) {
        if ((*it)->ready->is_complete()) {
            it = dev.tickets.erase(it);
            g_active_p2p_count.fetch_sub(1, std::memory_order_release);
        } else {
            ++it;
        }
    }
}

void enqueue_stream_wait_for_ticket(int dst_index, aclrtStream dst_stream,
                                    const std::shared_ptr<P2PTicket>& ticket) {
    if (detail::pipeline_enabled() && !detail::is_multithread_dispatch() &&
        !is_stream_capturing(dst_index, dst_stream)) {
        detail::TaskQueue::get().enqueue(dst_index, [ticket, dst_index, dst_stream]() {
            ticket->ready->wait_submitted();
            const uint64_t ev = ticket->ready->event.load(std::memory_order_acquire);
            if (ev != 0) {
                ForceDeviceGuard guard(dst_index);
                const aclError wret = aclrtStreamWaitEvent(
                    dst_stream, reinterpret_cast<aclrtEvent>(ev));
                if (wret != ACL_SUCCESS) {
                    (void)aclrtSynchronizeEvent(reinterpret_cast<aclrtEvent>(ev));
                }
            }
        });
        return;
    }
    ticket->ready->wait_submitted();
    const uint64_t ev = ticket->ready->event.load(std::memory_order_acquire);
    if (ev != 0) {
        ForceDeviceGuard guard(dst_index);
        const aclError wret = aclrtStreamWaitEvent(
            dst_stream, reinterpret_cast<aclrtEvent>(ev));
        if (wret != ACL_SUCCESS) {
            (void)aclrtSynchronizeEvent(reinterpret_cast<aclrtEvent>(ev));
        }
    }
}

} // namespace

bool has_pending_p2p() noexcept {
    return g_active_p2p_count.load(std::memory_order_acquire) > 0;
}

void await_pending_p2p_for_ptr(int dst_index, const void* dst_base, aclrtStream dst_stream) {
    if (!has_pending_p2p() || dst_base == nullptr) return;
    PendingP2PDevice& dev = pending_p2p_dev(dst_index);
    std::vector<std::shared_ptr<P2PTicket>> to_wait;
    {
        std::lock_guard<std::mutex> lk(dev.mu);
        prune_completed_tickets_locked(dev);
        for (const auto& t : dev.tickets) {
            if (t->dst_base != dst_base) continue;
            auto& ws = t->waited_streams;
            if (std::find(ws.begin(), ws.end(), dst_stream) == ws.end()) {
                ws.push_back(dst_stream);
                to_wait.push_back(t);
            }
        }
    }
    for (const auto& t : to_wait) {
        enqueue_stream_wait_for_ticket(dst_index, dst_stream, t);
    }
}

void await_pending_p2p_on_device(int dst_index, aclrtStream dst_stream) {
    if (!has_pending_p2p()) return;
    PendingP2PDevice& dev = pending_p2p_dev(dst_index);
    std::vector<std::shared_ptr<P2PTicket>> to_wait;
    {
        std::lock_guard<std::mutex> lk(dev.mu);
        prune_completed_tickets_locked(dev);
        for (const auto& t : dev.tickets) {
            auto& ws = t->waited_streams;
            if (std::find(ws.begin(), ws.end(), dst_stream) == ws.end()) {
                ws.push_back(dst_stream);
                to_wait.push_back(t);
            }
        }
    }
    for (const auto& t : to_wait) {
        t->ready->wait_submitted();
        const uint64_t ev = t->ready->event.load(std::memory_order_acquire);
        if (ev != 0) {
            DeviceGuard guard(dst_index);
            (void)aclrtStreamWaitEvent(dst_stream, reinterpret_cast<aclrtEvent>(ev));
        }
    }
}

void wait_all_p2p_to_device(int dst_index) {
    if (!has_pending_p2p()) return;
    PendingP2PDevice& dev = pending_p2p_dev(dst_index);
    std::vector<std::shared_ptr<P2PTicket>> snapshot;
    {
        std::lock_guard<std::mutex> lk(dev.mu);
        prune_completed_tickets_locked(dev);
        snapshot = dev.tickets;
    }
    for (const auto& t : snapshot) {
        t->ready->wait_complete();
    }
    {
        std::lock_guard<std::mutex> lk(dev.mu);
        prune_completed_tickets_locked(dev);
    }
}

void copy_between_devices(void* dst, int dst_index, const void* src, int src_index,
                          size_t nbytes, bool non_blocking,
                          void* dst_base, const void* src_base) {
    if (nbytes == 0) return;
    if (dst_index == src_index) {
        copy_on_device(dst, src, nbytes, dst_index);
        return;
    }
    if (dst_base == nullptr) dst_base = dst;
    if (src_base == nullptr) src_base = src;

    flush_launches(src_index);
    const aclrtStream src_stream = stream(src_index);
    if (has_pending_p2p()) [[unlikely]] {
        // Only wait if `src_base` itself is the destination of an in-flight P2P copy
        // onto `src_index`, avoiding false serialization with unrelated incoming P2P
        // (e.g. backward grad arriving on npu:0 while forward activation leaves npu:0).
        PendingP2PDevice& sdev = pending_p2p_dev(src_index);
        std::vector<std::shared_ptr<P2PTicket>> src_tickets;
        {
            std::lock_guard<std::mutex> lk(sdev.mu);
            prune_completed_tickets_locked(sdev);
            for (const auto& t : sdev.tickets) {
                if (t->dst_base == src_base) src_tickets.push_back(t);
            }
        }
        for (const auto& t : src_tickets) {
            t->ready->wait_submitted();
            const uint64_t ev = t->ready->event.load(std::memory_order_acquire);
            if (ev != 0) {
                DeviceGuard guard(src_index);
                (void)aclrtStreamWaitEvent(src_stream, reinterpret_cast<aclrtEvent>(ev));
            }
        }
    }

    // Direct P2P path (HCCS on Ascend A3): enable peer access in both
    // directions when supported.  When non_blocking=true and src_stream is
    // busy, offload the src_ev wait + P2P DMA onto a dedicated per-pair relay
    // thread and p2p_stream so the host thread returns immediately without
    // stalling 2-chip 1F1B pipelining.
    if (enable_peer_access(dst_index, src_index)) {
        (void)enable_peer_access(src_index, dst_index);
        bool src_idle = false;
        {
            DeviceGuard src_guard(src_index);
            aclrtStreamStatus st = ACL_STREAM_STATUS_NOT_READY;
            src_idle = (aclrtStreamQuery(src_stream, &st) == ACL_SUCCESS &&
                        st == ACL_STREAM_STATUS_COMPLETE);
        }

        const aclrtStream dst_stream = stream(dst_index);
        if (non_blocking && !src_idle &&
            !is_stream_capturing(src_index, src_stream) &&
            !is_stream_capturing(dst_index, dst_stream)) {
            uint64_t src_ev = 0;
            {
                DeviceGuard src_guard(src_index);
                src_ev = event_create(false);
                if (src_ev != 0 &&
                    aclrtRecordEvent(reinterpret_cast<aclrtEvent>(src_ev), src_stream) !=
                        ACL_SUCCESS) {
                    event_destroy(src_ev);
                    src_ev = 0;
                }
            }
            if (src_ev != 0) {
                // Order p2p_stream after prior work on dst_stream so recycled
                // CachingAllocator blocks cannot be overwritten out of order.
                flush_launches(dst_index);
                uint64_t dst_ready_ev = 0;
                {
                    DeviceGuard dst_guard(dst_index);
                    aclrtStreamStatus dst_st = ACL_STREAM_STATUS_NOT_READY;
                    if (aclrtStreamQuery(dst_stream, &dst_st) != ACL_SUCCESS ||
                        dst_st != ACL_STREAM_STATUS_COMPLETE) {
                        dst_ready_ev = event_create(false);
                        if (dst_ready_ev != 0 &&
                            aclrtRecordEvent(reinterpret_cast<aclrtEvent>(dst_ready_ev),
                                             dst_stream) != ACL_SUCCESS) {
                            event_destroy(dst_ready_ev);
                            dst_ready_ev = 0;
                        }
                    }
                }
                auto ticket = std::make_shared<P2PTicket>();
                ticket->src_index = src_index;
                ticket->dst_index = dst_index;
                ticket->dst = dst;
                ticket->src = src;
                ticket->dst_base = dst_base;
                ticket->nbytes = nbytes;
                ticket->src_ev = src_ev;
                ticket->dst_ready_ev = dst_ready_ev;
                ticket->p2p_stream = get_p2p_stream(dst_index);

                record_deferred_use(src_index, const_cast<void*>(src_base), ticket->ready);
                record_deferred_use(dst_index, dst_base, ticket->ready);
                {
                    PendingP2PDevice& dev = pending_p2p_dev(dst_index);
                    std::lock_guard<std::mutex> lk(dev.mu);
                    prune_completed_tickets_locked(dev);
                    dev.tickets.push_back(ticket);
                    g_active_p2p_count.fetch_add(1, std::memory_order_release);
                }
                enqueue_p2p_relay(std::move(ticket));
                return;
            }
        }

        flush_launches(dst_index);
        if (!src_idle) {
            DeviceGuard src_guard(src_index);
            TP_ACL_CHECK(aclrtSynchronizeStream(src_stream));
        }
        DeviceGuard dst_guard(dst_index);
        const aclError ret = aclrtMemcpyAsync(dst, nbytes, const_cast<void*>(src), nbytes,
                                              ACL_MEMCPY_DEVICE_TO_DEVICE, dst_stream);
        if (ret == ACL_SUCCESS) {
            if (!non_blocking) {
                TP_ACL_CHECK(aclrtSynchronizeStream(dst_stream));
            }
            return;
        }
        // Try synchronous D2D P2P if async returned an error.
        TP_ACL_CHECK(aclrtSynchronizeStream(dst_stream));
        if (aclrtMemcpy(dst, nbytes, src, nbytes, ACL_MEMCPY_DEVICE_TO_DEVICE) == ACL_SUCCESS) {
            return;
        }
    }

    // Fallback when peer access is not available: bounce through host memory.
    flush_launches(dst_index);
    std::unique_ptr<char[]> bounce(new char[nbytes]);
    copy_to_host(bounce.get(), src, nbytes, src_index);
    copy_to_device(dst, bounce.get(), nbytes, dst_index);
}

// ---------------------------------------------------------------------------
// High-bandwidth H2D / D2H transfers:
// On Ascend A3, HCCS/PCIe DMA achieves full bandwidth (~55 GB/s H2D, ~39 GB/s
// D2H) on 2 MiB THP-aligned ranges and pinned host memory, while 4 KiB-paged
// edge slices drop to ~5-10 GB/s.  For large (>= 4 MiB) pageable buffers whose
// start straddles a 2 MiB boundary, we transfer the 2 MiB-aligned THP interior
// directly via DMA and stage only the small (< 2 MiB) head/tail edge slices
// through a tiny 4 MiB per-device pinned buffer — overlapping the CPU edge
// memcpy 100% with the interior DMA so every DMA byte runs at full speed.
// ---------------------------------------------------------------------------

constexpr size_t kThpAlign = size_t(2) << 20;           // 2 MiB THP page size
constexpr size_t kThpSplitThreshold = size_t(4) << 20;  // 4 MiB
constexpr size_t kEdgePinnedBytes = size_t(4) << 20;    // head (<2M) + tail (<2M)

struct EdgePinnedBuf {
    std::mutex mu;
    int pid = 0;
    bool initialized = false;
    bool available = false;
    char* ptr = nullptr;

    bool init(int /*index*/) {
        const int cur_pid = static_cast<int>(::getpid());
        if (initialized && pid == cur_pid) return available;
        pid = cur_pid;
        initialized = true;
        ptr = nullptr;
        void* raw = nullptr;
        if (aclrtMallocHost(&raw, kEdgePinnedBytes) == ACL_SUCCESS) {
            ptr = static_cast<char*>(raw);
            available = true;
            return true;
        }
        available = false;
        return false;
    }
};

EdgePinnedBuf& edge_pinned_buf(int index) {
    static auto* bufs = new std::array<EdgePinnedBuf, kMaxDevices>();
    return (*bufs)[static_cast<size_t>(index)];
}

bool thp_aligned_memcpy(void* dst, const void* src, size_t nbytes, aclrtMemcpyKind kind,
                        int index, aclrtStream s) {
    if (nbytes < kThpSplitThreshold) return false;
    const uintptr_t host_addr =
        reinterpret_cast<uintptr_t>(kind == ACL_MEMCPY_HOST_TO_DEVICE ? src : dst);
    const uintptr_t dev_addr =
        reinterpret_cast<uintptr_t>(kind == ACL_MEMCPY_HOST_TO_DEVICE ? dst : src);
    // Relative 512-byte alignment must match so (dev + head) stays 512B aligned.
    if ((host_addr & 511u) != (dev_addr & 511u)) return false;
    const size_t head = (kThpAlign - (host_addr & (kThpAlign - 1u))) & (kThpAlign - 1u);
    if (head == 0 || head >= nbytes) return false;
    const size_t body = ((nbytes - head) / kThpAlign) * kThpAlign;
    if (body < kThpAlign) return false;
    const size_t tail = nbytes - head - body;

    // Order behind any in-flight stream work, skipping sync when stream is idle.
    aclrtStreamStatus st = ACL_STREAM_STATUS_NOT_READY;
    if (aclrtStreamQuery(s, &st) != ACL_SUCCESS || st != ACL_STREAM_STATUS_COMPLETE) {
        TP_ACL_CHECK(aclrtSynchronizeStream(s));
    }

    auto* d = static_cast<char*>(dst);
    const auto* c = static_cast<const char*>(src);

    // Align pinned tail offset to 512 bytes so tail DMA is 512B-aligned.
    const size_t tail_pin_off = (head + 511u) & ~size_t(511u);
    EdgePinnedBuf& edge = edge_pinned_buf(index);
    std::unique_lock<std::mutex> edge_lock(edge.mu, std::try_to_lock);
    if (edge_lock.owns_lock() && tail_pin_off + tail <= kEdgePinnedBytes && edge.init(index)) {
        if (kind == ACL_MEMCPY_HOST_TO_DEVICE) {
            std::memcpy(edge.ptr, c, head);
            TP_ACL_CHECK(aclrtMemcpy(d, head, edge.ptr, head, kind));
            TP_ACL_CHECK(aclrtMemcpy(d + head, body, c + head, body, kind));
            if (tail > 0) {
                std::memcpy(edge.ptr + tail_pin_off, c + head + body, tail);
                TP_ACL_CHECK(aclrtMemcpy(d + head + body, tail, edge.ptr + tail_pin_off, tail,
                                         kind));
            }
            return true;
        } else {
            TP_ACL_CHECK(aclrtMemcpy(edge.ptr, head, c, head, kind));
            std::memcpy(d, edge.ptr, head);
            TP_ACL_CHECK(aclrtMemcpy(d + head, body, c + head, body, kind));
            if (tail > 0) {
                TP_ACL_CHECK(aclrtMemcpy(edge.ptr + tail_pin_off, tail, c + head + body, tail,
                                         kind));
                std::memcpy(d + head + body, edge.ptr + tail_pin_off, tail);
            }
            return true;
        }
    }

    TP_ACL_CHECK(aclrtMemcpy(d, head, c, head, kind));
    TP_ACL_CHECK(aclrtMemcpy(d + head, body, c + head, body, kind));
    if (tail > 0) {
        TP_ACL_CHECK(aclrtMemcpy(d + head + body, tail, c + head + body, tail, kind));
    }
    return true;
}

// Stage pageable H2D copies up to 32 MiB through the caching pinned host pool
// so aclrtMemcpyAsync overlaps cleanly with the NPU stream without draining it,
// while completing the CPU read of host_src synchronously before returning.
void copy_to_device(void* device_dst, const void* host_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    const aclrtStream s = stream(index);
    constexpr size_t kPinnedStageMaxBytes = size_t(32) << 20;
    if (!is_stream_capturing(index, s) && nbytes <= kPinnedStageMaxBytes) {
        if (Allocator* pinned = pinned_allocator()) {
            DataPtr staged = pinned->allocate(nbytes);
            if (void* p = staged.get()) {
                std::memcpy(p, host_src, nbytes);
                TP_ACL_CHECK(aclrtMemcpyAsync(device_dst, nbytes, p, nbytes,
                                              ACL_MEMCPY_HOST_TO_DEVICE, s));
                record_pinned_stream(index, p);
                return;
            }
        }
    }
    if (!is_pinned_ptr(host_src) && !is_stream_capturing(index, s) &&
        thp_aligned_memcpy(device_dst, host_src, nbytes, ACL_MEMCPY_HOST_TO_DEVICE, index, s)) {
        return;
    }
    TP_ACL_CHECK(aclrtSynchronizeStream(s));
    TP_ACL_CHECK(aclrtMemcpy(device_dst, nbytes, host_src, nbytes, ACL_MEMCPY_HOST_TO_DEVICE));
}

void copy_to_host(void* host_dst, const void* device_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    if (has_pending_p2p()) [[unlikely]] {
        wait_all_p2p_to_device(index);
    }
    flush_launches(index);
    DeviceGuard guard(index);
    const aclrtStream s = stream(index);
    if (!is_pinned_ptr(host_dst) && !is_stream_capturing(index, s) &&
        thp_aligned_memcpy(host_dst, device_src, nbytes, ACL_MEMCPY_DEVICE_TO_HOST, index, s)) {
        return;
    }
    TP_ACL_CHECK(aclrtSynchronizeStream(s));
    TP_ACL_CHECK(aclrtMemcpy(host_dst, nbytes, device_src, nbytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

void copy_to_device_async(void* device_dst, const void* host_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtMemcpyAsync(device_dst, nbytes, const_cast<void*>(host_src), nbytes,
                                  ACL_MEMCPY_HOST_TO_DEVICE, stream(index)));
}

void copy_to_host_async(void* host_dst, const void* device_src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    const aclrtStream s = stream(index);
    if (has_pending_p2p()) [[unlikely]] {
        await_pending_p2p_on_device(index, s);
    }
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtMemcpyAsync(host_dst, nbytes, const_cast<void*>(device_src), nbytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST, s));
}

void copy_on_device(void* dst, const void* src, size_t nbytes, int index) {
    if (nbytes == 0) return;
    const aclrtStream s = stream(index);
    if (!is_stream_capturing(index, s)) {
        if (has_pending_p2p()) [[unlikely]] {
            await_pending_p2p_on_device(index, s);
        }
        flush_launches(index);
    }
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtMemcpyAsync(dst, nbytes, const_cast<void*>(src), nbytes,
                                  ACL_MEMCPY_DEVICE_TO_DEVICE, s));
}

void memset_on_device(void* dst, int32_t value, size_t nbytes, int index) {
    if (nbytes == 0) return;
    const aclrtStream s = stream(index);
    if (!is_stream_capturing(index, s)) {
        flush_launches(index);
    }
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtMemsetAsync(dst, nbytes, value, nbytes, s));
}

std::pair<size_t, size_t> memory_info(int index) {
    DeviceGuard guard(index);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes) != ACL_SUCCESS) {
        TP_ACL_CHECK(aclrtGetMemInfo(ACL_DDR_MEM, &free_bytes, &total_bytes));
    }
    return {free_bytes, total_bytes};
}

const char* device_name() {
    runtime_init();
    const char* name = aclrtGetSocName();
    return name == nullptr ? "" : name;
}

uint64_t event_create(bool blocking) {
    runtime_init();
    aclrtEvent event = nullptr;
    const aclError ret = blocking
        ? aclrtCreateEventWithFlag(&event, ACL_EVENT_SYNC)
        : aclrtCreateEvent(&event);
    if (ret != ACL_SUCCESS) return 0;
    return reinterpret_cast<uint64_t>(event);
}

void event_record(uint64_t event, int index) {
    if (event == 0) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtRecordEvent(reinterpret_cast<aclrtEvent>(event), stream(index)));
}

void event_record_on_stream(uint64_t event, int index, aclrtStream value) {
    if (event == 0 || value == nullptr) return;
    flush_launches(index);
    DeviceGuard guard(index);
    TP_ACL_CHECK(aclrtRecordEvent(reinterpret_cast<aclrtEvent>(event), value));
}

void event_synchronize(uint64_t event) {
    if (event == 0) return;
    TP_ACL_CHECK(aclrtSynchronizeEvent(reinterpret_cast<aclrtEvent>(event)));
}

bool event_query(uint64_t event) {
    if (event == 0) return true;
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_COMPLETE;
    TP_ACL_CHECK(aclrtQueryEventStatus(reinterpret_cast<aclrtEvent>(event), &status));
    return status == ACL_EVENT_RECORDED_STATUS_COMPLETE;
}

double event_elapsed_ms(uint64_t start, uint64_t end) {
    if (start == 0 || end == 0) return 0.0;
    float milliseconds = 0.0f;
    TP_ACL_CHECK(aclrtEventElapsedTime(
        &milliseconds, reinterpret_cast<aclrtEvent>(start),
        reinterpret_cast<aclrtEvent>(end)));
    return static_cast<double>(milliseconds);
}

void event_destroy(uint64_t event) {
    if (event == 0) return;
    (void)aclrtDestroyEvent(reinterpret_cast<aclrtEvent>(event));
}

} // namespace npu
} // namespace tensorplay
