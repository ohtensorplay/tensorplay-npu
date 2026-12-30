#include <acl/acl.h>

#include "aclrtlaunch_tp_chunked_fused_ce_online.h"

extern "C" int tp_chunked_fused_ce_online_launch(
    void* stream, const void* logits_chunk, const void* targets, void* running_max,
    void* running_sumexp, void* target_logit, unsigned rows, unsigned chunk_v,
    unsigned vocab_offset)
{
    const uint32_t blocks = (rows < 48u) ? (rows == 0u ? 1u : rows) : 48u;
    const aclError rc = aclrtlaunch_tp_chunked_fused_ce_online(
        blocks, static_cast<aclrtStream>(stream),
        static_cast<uint8_t*>(const_cast<void*>(logits_chunk)),
        static_cast<uint8_t*>(const_cast<void*>(targets)),
        static_cast<uint8_t*>(running_max),
        static_cast<uint8_t*>(running_sumexp),
        static_cast<uint8_t*>(target_logit),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(chunk_v),
        static_cast<uint32_t>(vocab_offset));
    return static_cast<int>(rc);
}
