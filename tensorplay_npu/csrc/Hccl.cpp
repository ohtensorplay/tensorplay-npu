// Collective communication for the Ascend NPU backend via Huawei HCCL (CANN 9.2).
//
// Loaded lazily via dlopen("libhccl.so") so the backend builds cleanly even
// when optional HCCL development headers are absent, while executing full
// native async HCCL collectives (AllReduce, Broadcast, Reduce, AllGather,
// ReduceScatter, Send, Recv, AlltoAll, AlltoAllV, Barrier) on dedicated
// communication streams with NPU event synchronization (zero device-wide stalls)
// and exposing HcclGetCommName for MC2 aclnnMatmulAllReduce compute-comm overlap.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <mutex>
#include <string>

#include "AscendRuntime.h"

namespace tensorplay {
namespace npu {
namespace {

constexpr size_t kHcclRootInfoBytes = 4108;
constexpr size_t kHcclCommNameMaxLen = 128;

using HcclComm = void*;
using HcclResult = int32_t;
constexpr HcclResult kHcclSuccess = 0;

struct HcclRootInfoRaw {
    char internal[kHcclRootInfoBytes];
};

// HCCL enum values verified against CANN 9.2.0 hccl/hccl_types.h
enum HcclDataType : int32_t {
    HCCL_DATA_TYPE_INT8 = 0,
    HCCL_DATA_TYPE_INT16 = 1,
    HCCL_DATA_TYPE_INT32 = 2,
    HCCL_DATA_TYPE_FP16 = 3,
    HCCL_DATA_TYPE_FP32 = 4,
    HCCL_DATA_TYPE_INT64 = 5,
    HCCL_DATA_TYPE_UINT64 = 6,
    HCCL_DATA_TYPE_UINT8 = 7,
    HCCL_DATA_TYPE_UINT16 = 8,
    HCCL_DATA_TYPE_UINT32 = 9,
    HCCL_DATA_TYPE_FP64 = 10,
    HCCL_DATA_TYPE_BFP16 = 11,
};

enum HcclReduceOp : int32_t {
    HCCL_REDUCE_SUM = 0,
    HCCL_REDUCE_PROD = 1,
    HCCL_REDUCE_MAX = 2,
    HCCL_REDUCE_MIN = 3,
};

struct HcclApi {
    void* lib = nullptr;
    HcclResult (*get_root_info)(HcclRootInfoRaw*) = nullptr;
    HcclResult (*comm_init_root_info)(uint32_t, const HcclRootInfoRaw*, uint32_t, HcclComm*) = nullptr;
    HcclResult (*comm_destroy)(HcclComm) = nullptr;
    HcclResult (*get_comm_name)(HcclComm, char*) = nullptr;
    const char* (*get_error_string)(HcclResult) = nullptr;
    HcclResult (*all_reduce)(void*, void*, uint64_t, int32_t, int32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*broadcast)(void*, uint64_t, int32_t, uint32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*reduce)(void*, void*, uint64_t, int32_t, int32_t, uint32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*all_gather)(void*, void*, uint64_t, int32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*reduce_scatter)(void*, void*, uint64_t, int32_t, int32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*send)(void*, uint64_t, int32_t, uint32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*recv)(void*, uint64_t, int32_t, uint32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*all_to_all)(const void*, uint64_t, int32_t, const void*, uint64_t, int32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*all_to_all_v)(const void*, const void*, const void*, int32_t, const void*, const void*, const void*, int32_t, HcclComm, aclrtStream) = nullptr;
    HcclResult (*barrier)(HcclComm, aclrtStream) = nullptr;
};

thread_local std::string g_hccl_error;
std::once_flag g_hccl_once;
HcclApi g_hccl;

void set_hccl_error(const std::string& msg) { g_hccl_error = msg; }

template <typename Fn>
void load_sym(void* lib, const char* name, Fn& out) {
    out = reinterpret_cast<Fn>(dlsym(lib, name));
}

const HcclApi& hccl_api() {
    std::call_once(g_hccl_once, []() {
        g_hccl.lib = dlopen("libhccl.so", RTLD_LAZY | RTLD_LOCAL);
        if (!g_hccl.lib) return;
        load_sym(g_hccl.lib, "HcclGetRootInfo", g_hccl.get_root_info);
        load_sym(g_hccl.lib, "HcclCommInitRootInfo", g_hccl.comm_init_root_info);
        load_sym(g_hccl.lib, "HcclCommDestroy", g_hccl.comm_destroy);
        load_sym(g_hccl.lib, "HcclGetCommName", g_hccl.get_comm_name);
        load_sym(g_hccl.lib, "HcclGetErrorString", g_hccl.get_error_string);
        load_sym(g_hccl.lib, "HcclAllReduce", g_hccl.all_reduce);
        load_sym(g_hccl.lib, "HcclBroadcast", g_hccl.broadcast);
        load_sym(g_hccl.lib, "HcclReduce", g_hccl.reduce);
        load_sym(g_hccl.lib, "HcclAllGather", g_hccl.all_gather);
        load_sym(g_hccl.lib, "HcclReduceScatter", g_hccl.reduce_scatter);
        load_sym(g_hccl.lib, "HcclSend", g_hccl.send);
        load_sym(g_hccl.lib, "HcclRecv", g_hccl.recv);
        load_sym(g_hccl.lib, "HcclAlltoAll", g_hccl.all_to_all);
        load_sym(g_hccl.lib, "HcclAlltoAllV", g_hccl.all_to_all_v);
        load_sym(g_hccl.lib, "HcclBarrier", g_hccl.barrier);
    });
    return g_hccl;
}

bool map_dtype(int code, int32_t* out) {
    switch (code) {
        case 0: *out = HCCL_DATA_TYPE_UINT8; return true;
        case 1: *out = HCCL_DATA_TYPE_INT8; return true;
        case 2: *out = HCCL_DATA_TYPE_INT16; return true;
        case 3: *out = HCCL_DATA_TYPE_INT32; return true;
        case 4: *out = HCCL_DATA_TYPE_INT64; return true;
        case 5: *out = HCCL_DATA_TYPE_FP16; return true;
        case 6: *out = HCCL_DATA_TYPE_FP32; return true;
        case 7: *out = HCCL_DATA_TYPE_BFP16; return true;
        case 8: *out = HCCL_DATA_TYPE_UINT64; return true;
        case 9: *out = HCCL_DATA_TYPE_FP64; return true;
        default: return false;
    }
}

bool map_reduce_op(int code, int32_t* out) {
    switch (code) {
        case 0: *out = HCCL_REDUCE_SUM; return true;
        case 1: *out = HCCL_REDUCE_PROD; return true;
        case 2: *out = HCCL_REDUCE_MAX; return true;
        case 3: *out = HCCL_REDUCE_MIN; return true;
        default: return false;
    }
}

int check_hccl(HcclResult rc, const char* what) {
    if (rc == kHcclSuccess) return 0;
    const auto& api = hccl_api();
    const char* err_str = api.get_error_string ? api.get_error_string(rc) : nullptr;
    std::string msg = std::string("HCCL ") + what + " failed with code " + std::to_string(rc);
    if (err_str && *err_str != '\0') {
        msg += " (";
        msg += err_str;
        msg += ")";
    }
    set_hccl_error(msg);
    return -1;
}

aclrtStream resolve_stream(int device, uint64_t stream_handle) {
    return stream_handle != 0 ? reinterpret_cast<aclrtStream>(stream_handle)
                              : npu::current_stream(device);
}

} // namespace

extern "C" {

const char* tp_npu_hccl_last_error() { return g_hccl_error.c_str(); }

int tp_npu_hccl_available() {
    const auto& api = hccl_api();
    return (api.lib != nullptr && api.get_root_info != nullptr &&
            api.comm_init_root_info != nullptr && api.all_reduce != nullptr)
               ? 1
               : 0;
}

int tp_npu_hccl_root_info_bytes() { return static_cast<int>(kHcclRootInfoBytes); }

int tp_npu_hccl_get_root_info(void* out) {
    const auto& api = hccl_api();
    if (!api.get_root_info || !out) {
        set_hccl_error("HCCL HcclGetRootInfo unavailable or null buffer");
        return -1;
    }
    return check_hccl(api.get_root_info(static_cast<HcclRootInfoRaw*>(out)), "GetRootInfo");
}

int tp_npu_hccl_comm_init(int rank, int nranks, int device, const void* root_info, void** comm_out) {
    const auto& api = hccl_api();
    if (!api.comm_init_root_info || !root_info || !comm_out) {
        set_hccl_error("HCCL HcclCommInitRootInfo unavailable or null arg");
        return -1;
    }
    try {
        npu::set_device(device);
        HcclComm comm = nullptr;
        int rc = check_hccl(
            api.comm_init_root_info(static_cast<uint32_t>(nranks),
                                    static_cast<const HcclRootInfoRaw*>(root_info),
                                    static_cast<uint32_t>(rank), &comm),
            "CommInitRootInfo");
        if (rc == 0) *comm_out = comm;
        return rc;
    } catch (const std::exception& e) {
        set_hccl_error(e.what());
        return -1;
    }
}

int tp_npu_hccl_comm_destroy(void* comm) {
    const auto& api = hccl_api();
    if (!api.comm_destroy || !comm) return 0;
    return check_hccl(api.comm_destroy(comm), "CommDestroy");
}

int tp_npu_hccl_get_comm_name(void* comm, char* out, int maxlen) {
    const auto& api = hccl_api();
    if (!api.get_comm_name || !comm || !out || maxlen <= 0) {
        set_hccl_error("HCCL HcclGetCommName unavailable or invalid buffer");
        return -1;
    }
    char buf[kHcclCommNameMaxLen + 1];
    std::memset(buf, 0, sizeof(buf));
    int rc = check_hccl(api.get_comm_name(comm, buf), "GetCommName");
    if (rc != 0) return rc;
    std::strncpy(out, buf, static_cast<size_t>(maxlen - 1));
    out[maxlen - 1] = '\0';
    return 0;
}

// -- Stream-aware collectives (stream_handle == 0 -> current stream) ---------

int tp_npu_hccl_all_reduce_stream(void* send_buf, void* recv_buf, size_t count, int dtype_code,
                                  int op_code, int device, void* comm, uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0, op = 0;
    if (!api.all_reduce || !comm || !map_dtype(dtype_code, &dt) || !map_reduce_op(op_code, &op)) {
        set_hccl_error("HCCL AllReduce invalid argument or unavailable");
        return -1;
    }
    return check_hccl(api.all_reduce(send_buf, recv_buf, static_cast<uint64_t>(count), dt, op,
                                     comm, resolve_stream(device, stream_handle)),
                      "AllReduce");
}

int tp_npu_hccl_broadcast_stream(void* buf, size_t count, int dtype_code, int root, int device,
                                 void* comm, uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0;
    if (!api.broadcast || !comm || !map_dtype(dtype_code, &dt)) {
        set_hccl_error("HCCL Broadcast invalid argument or unavailable");
        return -1;
    }
    return check_hccl(api.broadcast(buf, static_cast<uint64_t>(count), dt,
                                    static_cast<uint32_t>(root), comm,
                                    resolve_stream(device, stream_handle)),
                      "Broadcast");
}

int tp_npu_hccl_reduce_stream(void* send_buf, void* recv_buf, size_t count, int dtype_code,
                              int op_code, int root, int device, void* comm,
                              uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0, op = 0;
    if (!api.reduce || !comm || !map_dtype(dtype_code, &dt) || !map_reduce_op(op_code, &op)) {
        set_hccl_error("HCCL Reduce invalid argument or unavailable");
        return -1;
    }
    return check_hccl(api.reduce(send_buf, recv_buf, static_cast<uint64_t>(count), dt, op,
                                 static_cast<uint32_t>(root), comm,
                                 resolve_stream(device, stream_handle)),
                      "Reduce");
}

int tp_npu_hccl_all_gather_stream(void* send_buf, void* recv_buf, size_t send_count, int dtype_code,
                                  int device, void* comm, uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0;
    if (!api.all_gather || !comm || !map_dtype(dtype_code, &dt)) {
        set_hccl_error("HCCL AllGather invalid argument or unavailable");
        return -1;
    }
    return check_hccl(api.all_gather(send_buf, recv_buf, static_cast<uint64_t>(send_count), dt,
                                     comm, resolve_stream(device, stream_handle)),
                      "AllGather");
}

int tp_npu_hccl_reduce_scatter_stream(void* send_buf, void* recv_buf, size_t recv_count,
                                      int dtype_code, int op_code, int device, void* comm,
                                      uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0, op = 0;
    if (!api.reduce_scatter || !comm || !map_dtype(dtype_code, &dt) ||
        !map_reduce_op(op_code, &op)) {
        set_hccl_error("HCCL ReduceScatter invalid argument or unavailable");
        return -1;
    }
    return check_hccl(api.reduce_scatter(send_buf, recv_buf, static_cast<uint64_t>(recv_count), dt,
                                         op, comm, resolve_stream(device, stream_handle)),
                      "ReduceScatter");
}

int tp_npu_hccl_send_stream(void* buf, size_t count, int dtype_code, int dst_rank, int device,
                            void* comm, uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0;
    if (!api.send || !comm || !map_dtype(dtype_code, &dt)) {
        set_hccl_error("HCCL Send invalid argument or unavailable");
        return -1;
    }
    return check_hccl(api.send(buf, static_cast<uint64_t>(count), dt,
                               static_cast<uint32_t>(dst_rank), comm,
                               resolve_stream(device, stream_handle)),
                      "Send");
}

int tp_npu_hccl_recv_stream(void* buf, size_t count, int dtype_code, int src_rank, int device,
                            void* comm, uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0;
    if (!api.recv || !comm || !map_dtype(dtype_code, &dt)) {
        set_hccl_error("HCCL Recv invalid argument or unavailable");
        return -1;
    }
    return check_hccl(api.recv(buf, static_cast<uint64_t>(count), dt,
                               static_cast<uint32_t>(src_rank), comm,
                               resolve_stream(device, stream_handle)),
                      "Recv");
}

int tp_npu_hccl_all_to_all_stream(void* send_buf, void* recv_buf, size_t count_per_rank,
                                  int dtype_code, int device, void* comm, uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0;
    if (!api.all_to_all || !comm || !map_dtype(dtype_code, &dt)) {
        set_hccl_error("HCCL AlltoAll invalid argument or unavailable");
        return -1;
    }
    const auto cnt = static_cast<uint64_t>(count_per_rank);
    return check_hccl(
        api.all_to_all(send_buf, cnt, dt, recv_buf, cnt, dt, comm,
                       resolve_stream(device, stream_handle)),
        "AlltoAll");
}

int tp_npu_hccl_all_to_all_v_stream(const void* send_buf, const uint64_t* send_counts,
                                    const uint64_t* send_displs, void* recv_buf,
                                    const uint64_t* recv_counts, const uint64_t* recv_displs,
                                    int dtype_code, int device, void* comm,
                                    uint64_t stream_handle) {
    const auto& api = hccl_api();
    int32_t dt = 0;
    if (!api.all_to_all_v || !comm || !map_dtype(dtype_code, &dt)) {
        set_hccl_error("HCCL AlltoAllV invalid argument or unavailable");
        return -1;
    }
    return check_hccl(
        api.all_to_all_v(send_buf, send_counts, send_displs, dt, recv_buf, recv_counts,
                         recv_displs, dt, comm, resolve_stream(device, stream_handle)),
        "AlltoAllV");
}

int tp_npu_hccl_has_barrier() {
    return hccl_api().barrier != nullptr ? 1 : 0;
}

int tp_npu_hccl_barrier_stream(int device, void* comm, uint64_t stream_handle) {
    const auto& api = hccl_api();
    if (!api.barrier || !comm) {
        set_hccl_error("HCCL Barrier invalid argument or unavailable");
        return -1;
    }
    return check_hccl(api.barrier(comm, resolve_stream(device, stream_handle)), "Barrier");
}

// -- Backwards-compatible current-stream wrappers ----------------------------

int tp_npu_hccl_all_reduce(void* send_buf, void* recv_buf, size_t count, int dtype_code,
                           int op_code, int device, void* comm) {
    return tp_npu_hccl_all_reduce_stream(send_buf, recv_buf, count, dtype_code, op_code, device,
                                         comm, 0);
}

int tp_npu_hccl_broadcast(void* buf, size_t count, int dtype_code, int root, int device,
                          void* comm) {
    return tp_npu_hccl_broadcast_stream(buf, count, dtype_code, root, device, comm, 0);
}

int tp_npu_hccl_reduce(void* send_buf, void* recv_buf, size_t count, int dtype_code, int op_code,
                       int root, int device, void* comm) {
    return tp_npu_hccl_reduce_stream(send_buf, recv_buf, count, dtype_code, op_code, root, device,
                                     comm, 0);
}

int tp_npu_hccl_all_gather(void* send_buf, void* recv_buf, size_t send_count, int dtype_code,
                           int device, void* comm) {
    return tp_npu_hccl_all_gather_stream(send_buf, recv_buf, send_count, dtype_code, device, comm,
                                         0);
}

int tp_npu_hccl_reduce_scatter(void* send_buf, void* recv_buf, size_t recv_count, int dtype_code,
                               int op_code, int device, void* comm) {
    return tp_npu_hccl_reduce_scatter_stream(send_buf, recv_buf, recv_count, dtype_code, op_code,
                                             device, comm, 0);
}

int tp_npu_hccl_send(void* buf, size_t count, int dtype_code, int dst_rank, int device,
                     void* comm) {
    return tp_npu_hccl_send_stream(buf, count, dtype_code, dst_rank, device, comm, 0);
}

int tp_npu_hccl_recv(void* buf, size_t count, int dtype_code, int src_rank, int device,
                     void* comm) {
    return tp_npu_hccl_recv_stream(buf, count, dtype_code, src_rank, device, comm, 0);
}

int tp_npu_hccl_all_to_all(void* send_buf, void* recv_buf, size_t count_per_rank, int dtype_code,
                           int device, void* comm) {
    return tp_npu_hccl_all_to_all_stream(send_buf, recv_buf, count_per_rank, dtype_code, device,
                                         comm, 0);
}

// Stream-level synchronization (replaces device-wide stall).
int tp_npu_hccl_synchronize_stream(int device, uint64_t stream_handle) {
    try {
        npu::stream_synchronize(device, resolve_stream(device, stream_handle));
        return 0;
    } catch (const std::exception& e) {
        set_hccl_error(e.what());
        return -1;
    }
}

int tp_npu_hccl_synchronize(int device) {
    try {
        npu::stream_synchronize(device, npu::current_stream(device));
        return 0;
    } catch (const std::exception& e) {
        set_hccl_error(e.what());
        return -1;
    }
}

} // extern "C"
} // namespace npu
} // namespace tensorplay
