#pragma once

// Native CANN 9.2+ ACLGraph capture and replay (aclmdlRI) with graph-private
// MemPool integration.

#include <cstdint>

#include <acl/acl.h>

#include "AscendAllocator.h"
#include "AscendRuntime.h"

namespace tensorplay {
namespace npu {

// Parse capture error mode string ("global", "thread_local", "relaxed").
aclmdlRICaptureMode parse_capture_mode(const char* mode_str);

class AscendGraph {
public:
    AscendGraph() = default;
    ~AscendGraph();

    AscendGraph(const AscendGraph&) = delete;
    AscendGraph& operator=(const AscendGraph&) = delete;

    // Begin capturing work submitted to ``capture_stream`` (or the current
    // stream when null).  Allocations during capture are routed to ``pool``
    // (a fresh private MemPool when ``pool == 0``).
    void capture_begin(MemPoolId pool = 0,
                       aclmdlRICaptureMode mode = ACL_MODEL_RI_CAPTURE_MODE_GLOBAL,
                       aclrtStream capture_stream = nullptr);

    // End capture on the stream started by ``capture_begin`` and produce the
    // executable ``aclmdlRI`` handle.
    void capture_end();

    // No-op: ``aclmdlRICaptureEnd`` already produces an executable ``aclmdlRI``.
    void instantiate();

    // Replay the captured graph asynchronously on ``replay_stream`` (or the
    // current stream on the graph's device when null).
    void replay(aclrtStream replay_stream = nullptr);

    // Call ``aclmdlRIUpdate`` on the captured graph.
    void update();

    // Destroy the ``aclmdlRI`` handle and release the private MemPool reference.
    void reset();

    // Enable verbose JSON diagnostics for ``debug_dump``.
    void enable_debug_mode();

    // Dump the captured graph structure as JSON to ``path``.
    void debug_dump(const char* path, bool verbose = false);

    MemPoolId pool_id() const noexcept { return pool_id_; }
    int device_index() const noexcept { return device_index_; }
    bool has_graph() const noexcept { return model_ri_ != nullptr; }
    bool is_capturing() const noexcept { return capturing_; }
    aclmdlRI raw_handle() const noexcept { return model_ri_; }

private:
    aclmdlRI model_ri_ = nullptr;
    aclrtStream capture_stream_ = nullptr;
    int device_index_ = -1;
    MemPoolId pool_id_ = 0;
    bool holds_pool_ref_ = false;
    bool capturing_ = false;
    bool debug_mode_ = false;
};

} // namespace npu
} // namespace tensorplay
