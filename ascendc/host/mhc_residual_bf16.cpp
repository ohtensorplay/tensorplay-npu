#include <acl/acl.h>

#include "aclrtlaunch_tp_mhc_residual_bf16_fused.h"

extern "C" int tp_mhc_residual_bf16_fused_launch(void* stream, const void* streams,
                                                 const void* branch_out, const void* h_res,
                                                 const void* h_post, void* out, unsigned tokens,
                                                 unsigned num_streams, unsigned hidden)
{
    const uint32_t blocks = (tokens < 48u) ? (tokens == 0u ? 1u : tokens) : 48u;
    const aclError rc = aclrtlaunch_tp_mhc_residual_bf16_fused(
        blocks, static_cast<aclrtStream>(stream),
        static_cast<uint8_t*>(const_cast<void*>(streams)),
        static_cast<uint8_t*>(const_cast<void*>(branch_out)),
        static_cast<uint8_t*>(const_cast<void*>(h_res)),
        static_cast<uint8_t*>(const_cast<void*>(h_post)),
        static_cast<uint8_t*>(out),
        static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(num_streams),
        static_cast<uint32_t>(hidden));
    return static_cast<int>(rc);
}
