#include <acl/acl.h>

#include "aclrtlaunch_tp_prelu_bwd.h"

// Plain C entry point for the TensorPlay backend: it owns no framework types,
// so the backend can resolve it through dlopen and hand it raw device pointers.

extern "C" int tp_prelu_bwd_launch(void* stream, const void* x, const void* g, const void* w,
                                  void* dx, void* dw, unsigned channels, unsigned per_channel,
                                  unsigned runs)
{
    const aclError rc = aclrtlaunch_tp_prelu_bwd(
        8u, static_cast<aclrtStream>(stream), static_cast<uint8_t*>(const_cast<void*>(x)),
        static_cast<uint8_t*>(const_cast<void*>(g)), static_cast<uint8_t*>(const_cast<void*>(w)),
        static_cast<uint8_t*>(dx), static_cast<uint8_t*>(dw), static_cast<uint32_t>(channels),
        static_cast<uint32_t>(per_channel), static_cast<uint32_t>(runs));
    return static_cast<int>(rc);
}
