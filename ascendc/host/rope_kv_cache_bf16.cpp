#include <acl/acl.h>

#include "aclrtlaunch_tp_rope_kv_cache_bf16.h"

extern "C" int tp_rope_kv_cache_bf16_launch(
    void* stream, const void* q_in, const void* k_in, const void* v_in,
    const void* positions, const void* slot_mapping,
    const void* cos_cache, const void* sin_cache, const void* active,
    void* k_cache, void* v_cache, void* q_out,
    unsigned tokens, unsigned num_q_heads, unsigned num_kv_heads, unsigned head_dim,
    unsigned q_row_stride, unsigned k_row_stride, unsigned v_row_stride, unsigned has_active)
{
    const uint32_t total_work =
        static_cast<uint32_t>(tokens) * static_cast<uint32_t>(num_q_heads + num_kv_heads);
    const uint32_t blocks = (total_work == 0u) ? 1u : (total_work < 48u ? total_work : 48u);
    const aclError rc = aclrtlaunch_tp_rope_kv_cache_bf16(
        blocks, static_cast<aclrtStream>(stream),
        static_cast<uint8_t*>(const_cast<void*>(q_in)),
        static_cast<uint8_t*>(const_cast<void*>(k_in)),
        static_cast<uint8_t*>(const_cast<void*>(v_in)),
        static_cast<uint8_t*>(const_cast<void*>(positions)),
        static_cast<uint8_t*>(const_cast<void*>(slot_mapping)),
        static_cast<uint8_t*>(const_cast<void*>(cos_cache)),
        static_cast<uint8_t*>(const_cast<void*>(sin_cache)),
        static_cast<uint8_t*>(const_cast<void*>(active)),
        static_cast<uint8_t*>(k_cache),
        static_cast<uint8_t*>(v_cache),
        static_cast<uint8_t*>(q_out),
        static_cast<uint32_t>(tokens),
        static_cast<uint32_t>(num_q_heads),
        static_cast<uint32_t>(num_kv_heads),
        static_cast<uint32_t>(head_dim),
        static_cast<uint32_t>(q_row_stride),
        static_cast<uint32_t>(k_row_stride),
        static_cast<uint32_t>(v_row_stride),
        static_cast<uint32_t>(has_active));
    return static_cast<int>(rc);
}
