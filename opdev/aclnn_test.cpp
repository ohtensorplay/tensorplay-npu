// Standalone AclNN invocation of the AddCustom operator: no tensorplay, no
// dispatcher — plain AscendCL two-phase calls. Prints y[0..3] at the end.
#include <acl/acl.h>
#include <aclnn/acl_meta.h>

#include <cstdint>
#include <cstring>
#include <iostream>

#include "aclnn_add_custom.h"

#define CHECK(x)                                                        \
    do {                                                                \
        auto _r = (x);                                                  \
        if (_r != ACL_SUCCESS) {                                        \
            std::cerr << "ACL error at " << #x << " = " << _r << "\n";  \
            return 1;                                                   \
        }                                                               \
    } while (0)

int main() {
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));

    constexpr int64_t n = 128;
    // fp16 3.0 and 4.0, filled by bit pattern.
    uint16_t* x1h = new uint16_t[n];
    uint16_t* x2h = new uint16_t[n];
    for (int64_t i = 0; i < n; ++i) {
        x1h[i] = 0x4300;  // 3.0
        x2h[i] = 0x4400;  // 4.0
    }
    void *dx1 = nullptr, *dx2 = nullptr, *dy = nullptr;
    size_t bytes = n * sizeof(uint16_t);
    CHECK(aclrtMalloc(&dx1, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dx2, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dy, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dx1, bytes, x1h, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dx2, bytes, x2h, bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t shape[1] = {n};
    int64_t strides[1] = {1};
    int64_t storage[1] = {n};
    aclTensor* t1 = aclCreateTensor(shape, 1, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND,
                                    storage, 1, dx1);
    aclTensor* t2 = aclCreateTensor(shape, 1, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND,
                                    storage, 1, dx2);
    aclTensor* ty = aclCreateTensor(shape, 1, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND,
                                    storage, 1, dy);

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    auto st = aclnnAddCustomGetWorkspaceSize(t1, t2, ty, &ws_size, &executor);
    const char* msg1 = aclGetRecentErrMsg();
    std::cout << "get_ws status=" << st << " ws_size=" << ws_size
              << " msg=" << (msg1 ? msg1 : "(none)") << "\n";
    void* ws = nullptr;
    if (ws_size > 0) CHECK(aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST));
    auto st2 = aclnnAddCustom(ws, ws_size, executor, stream);
    std::cout << "execute status=" << st2 << "\n";
    CHECK(aclrtSynchronizeStream(stream));

    uint16_t* host = new uint16_t[n];
    CHECK(aclrtMemcpy(host, bytes, dy, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    std::cout << "y[0..3] = " << host[0] << " " << host[1] << " " << host[2] << " "
              << host[3] << " (0x4300=3.5, 0x4400=4.0, sum 0x4780=7.5)\n";
    std::cout << (host[0] == 0x4780 ? "CUSTOM OP WORKS" : "CUSTOM OP WRONG") << "\n";
    return 0;
}
