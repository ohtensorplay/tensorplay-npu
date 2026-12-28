#include "AscendGraph.h"

#include <cstring>

#include "AscendOpApi.h"
#include "Exception.h"

namespace tensorplay {
namespace npu {

aclmdlRICaptureMode parse_capture_mode(const char* mode_str) {
    if (mode_str == nullptr || std::strcmp(mode_str, "global") == 0) {
        return ACL_MODEL_RI_CAPTURE_MODE_GLOBAL;
    }
    if (std::strcmp(mode_str, "thread_local") == 0) {
        return ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL;
    }
    if (std::strcmp(mode_str, "relaxed") == 0) {
        return ACL_MODEL_RI_CAPTURE_MODE_RELAXED;
    }
    TP_CHECK(false, "invalid NPU graph capture_error_mode '", mode_str,
             "': expected 'global', 'thread_local', or 'relaxed'");
    return ACL_MODEL_RI_CAPTURE_MODE_GLOBAL;
}

AscendGraph::~AscendGraph() {
    try {
        reset();
    } catch (...) {
    }
}

void AscendGraph::capture_begin(MemPoolId pool, aclmdlRICaptureMode mode,
                                aclrtStream capture_stream) {
    TP_CHECK(!capturing_, "NPUGraph capture is already active on this graph");
    if (model_ri_ != nullptr) {
        reset();
    }

    const int dev = current_device();
    aclrtStream s = capture_stream != nullptr ? capture_stream : current_stream(dev);
    TP_CHECK(s != nullptr, "cannot capture NPUGraph on a null stream");

    // Drain any queued eager launches before capture begins so the async worker
    // never races into or behind the capture boundary.
    detail::TaskQueue::get().drain(dev);

    DeviceGuard guard(dev);
    // Ensure all prior work on the capture stream has completed cleanly.
    TP_ACL_CHECK(aclrtSynchronizeStream(s));

    const MemPoolId resolved_pool = pool != 0 ? pool : next_mem_pool_id();
    begin_allocate_to_pool(dev, resolved_pool);

    const aclError ret = aclmdlRICaptureBegin(s, mode);
    if (ret != ACL_SUCCESS) {
        end_allocate_to_pool(dev, resolved_pool);
        release_mem_pool(dev, resolved_pool);
        TP_CHECK(false, "aclmdlRICaptureBegin failed: ", aclGetRecentErrMsg(),
                 " (code=", static_cast<int>(ret), ")");
    }

    device_index_ = dev;
    capture_stream_ = s;
    pool_id_ = resolved_pool;
    holds_pool_ref_ = true;
    capturing_ = true;
    notify_capture_begin(dev, s);
}

void AscendGraph::capture_end() {
    TP_CHECK(capturing_, "NPUGraph.capture_end() called without an active capture");
    const int dev = device_index_;
    aclrtStream s = capture_stream_;
    const MemPoolId pool = pool_id_;

    capturing_ = false;
    notify_capture_end(dev, s);
    end_allocate_to_pool(dev, pool);

    DeviceGuard guard(dev);
    aclmdlRI ri = nullptr;
    const aclError ret = aclmdlRICaptureEnd(s, &ri);
    if (ret != ACL_SUCCESS || ri == nullptr) {
        if (ri != nullptr) {
            (void)aclmdlRIDestroy(ri);
        }
        if (holds_pool_ref_) {
            holds_pool_ref_ = false;
            release_mem_pool(dev, pool);
        }
        TP_CHECK(false, "aclmdlRICaptureEnd failed: ", aclGetRecentErrMsg(),
                 " (code=", static_cast<int>(ret), ")");
    }
    model_ri_ = ri;
}

void AscendGraph::instantiate() {
    // aclmdlRICaptureEnd directly produces an executable aclmdlRI handle.
    TP_CHECK(model_ri_ != nullptr, "NPUGraph.instantiate() called before capture_end()");
}

void AscendGraph::replay(aclrtStream replay_stream) {
    TP_CHECK(model_ri_ != nullptr, "NPUGraph.replay() called before capture_end()");
    const int dev = device_index_;
    // Ensure any eager ops queued before replay reach the stream first.
    flush_launches(dev);
    DeviceGuard guard(dev);
    aclrtStream s = replay_stream != nullptr ? replay_stream : current_stream(dev);
    TP_ACL_CHECK(aclmdlRIExecuteAsync(model_ri_, s));
}

void AscendGraph::update() {
    TP_CHECK(model_ri_ != nullptr, "NPUGraph.update() called before capture_end()");
    DeviceGuard guard(device_index_);
    TP_ACL_CHECK(aclmdlRIUpdate(model_ri_));
}

void AscendGraph::reset() {
    if (capturing_) {
        // Best-effort abort of an abandoned capture.
        const int dev = device_index_;
        aclrtStream s = capture_stream_;
        capturing_ = false;
        notify_capture_end(dev, s);
        end_allocate_to_pool(dev, pool_id_);
        DeviceGuard guard(dev);
        aclmdlRI ri = nullptr;
        if (aclmdlRICaptureEnd(s, &ri) == ACL_SUCCESS && ri != nullptr) {
            (void)aclmdlRIDestroy(ri);
        }
    }
    if (model_ri_ != nullptr) {
        DeviceGuard guard(device_index_);
        // Ensure no replay is still executing before destroying the model RI.
        if (!is_any_stream_capturing()) {
            flush_launches(device_index_);
            (void)aclrtSynchronizeDevice();
        }
        (void)aclmdlRIDestroy(model_ri_);
        model_ri_ = nullptr;
    }
    if (holds_pool_ref_ && device_index_ >= 0 && pool_id_ != 0) {
        holds_pool_ref_ = false;
        release_mem_pool(device_index_, pool_id_);
    }
    capture_stream_ = nullptr;
}

void AscendGraph::enable_debug_mode() { debug_mode_ = true; }

void AscendGraph::debug_dump(const char* path, bool verbose) {
    TP_CHECK(model_ri_ != nullptr, "NPUGraph.debug_dump() called before capture_end()");
    TP_CHECK(path != nullptr && path[0] != '\0', "NPUGraph.debug_dump() requires a non-empty path");
    DeviceGuard guard(device_index_);
    const uint32_t flags =
        (verbose || debug_mode_) ? ACL_MDLRI_DEBUG_JSON_PRINT_VERBOSE
                                 : ACL_MDLRI_DEBUG_JSON_PRINT_SUMMARY;
    TP_ACL_CHECK(aclmdlRIDebugJsonPrint(model_ri_, path, flags));
}

} // namespace npu
} // namespace tensorplay
