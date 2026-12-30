// Fused 48-core BF16 NeoX RoPE + Masked/Unmasked Paged KV Cache Scatter for
// AscendC Vector cores.
//
// Replaces 4+ separate CANN ops per decoder layer (cos/sin gather, RoPE(Q),
// RoPE(K), scatter(K), scatter(V), plus active-token masking) with a single
// ACLGraph-capturable AI Core kernel launch:
//   - Parallelizes across tokens * (num_q_heads + num_kv_heads) work items
//     across up to 48 AI Cores (so even B=1 launches 40 cores in parallel for
//     32Q + 8KV heads).
//   - Supports arbitrary token row strides on Q/K/V so fused QKV slices work
//     with zero contiguous copies.
//   - Caches FP32 cos/sin in UB per token when a core handles multiple heads
//     of the same token, rotates in FP32 with RoundMode::CAST_RINT back to
//     BF16, and scatters rotated K and raw V directly into paged KV caches.
//   - Handles optional active mask in-kernel (zeros inactive Q rows, skips KV
//     writes) with zero host syncs and full ACLGraph capture compatibility.

#include "kernel_operator.h"

constexpr uint32_t kRopeMaxHeadDim = 512;
constexpr uint32_t kRopeMaxHalfDim = kRopeMaxHeadDim / 2;

class RopeKvCacheBf16Fused {
public:
    __aicore__ inline RopeKvCacheBf16Fused() {}

    __aicore__ inline void Init(GM_ADDR q_in, GM_ADDR k_in, GM_ADDR v_in,
                                GM_ADDR positions, GM_ADDR slot_mapping,
                                GM_ADDR cos_cache, GM_ADDR sin_cache,
                                GM_ADDR active,
                                GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR q_out,
                                uint32_t tokens, uint32_t num_q_heads,
                                uint32_t num_kv_heads, uint32_t head_dim,
                                uint32_t q_row_stride, uint32_t k_row_stride,
                                uint32_t v_row_stride, uint32_t has_active)
    {
        this->tokens = tokens;
        this->numQHeads = num_q_heads;
        this->numKvHeads = num_kv_heads;
        this->headDim = head_dim;
        this->halfDim = head_dim / 2;
        this->qRowStride = q_row_stride;
        this->kRowStride = k_row_stride;
        this->vRowStride = v_row_stride;
        this->hasActive = has_active;
        this->headsPerTok = num_q_heads + num_kv_heads;

        const uint32_t totalWork = tokens * this->headsPerTok;
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t perBlock = (totalWork + blockNum - 1) / blockNum;
        this->firstWork = blockIdx * perBlock;
        this->workCount =
            (this->firstWork >= totalWork)
                ? 0u
                : ((this->firstWork + perBlock > totalWork)
                       ? (totalWork - this->firstWork)
                       : perBlock);

        qInGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_in);
        kInGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_in);
        vInGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_in);
        posGm.SetGlobalBuffer((__gm__ int64_t*)positions);
        slotGm.SetGlobalBuffer((__gm__ int64_t*)slot_mapping);
        cosGm.SetGlobalBuffer((__gm__ float*)cos_cache);
        sinGm.SetGlobalBuffer((__gm__ float*)sin_cache);
        activeGm.SetGlobalBuffer((__gm__ uint8_t*)active);
        kCacheGm.SetGlobalBuffer((__gm__ bfloat16_t*)k_cache);
        vCacheGm.SetGlobalBuffer((__gm__ bfloat16_t*)v_cache);
        qOutGm.SetGlobalBuffer((__gm__ bfloat16_t*)q_out);

        if (this->workCount > 0u && this->headDim > 0u && this->headDim <= kRopeMaxHeadDim) {
            pipe.InitBuffer(inBf16Q, 1, this->headDim * sizeof(bfloat16_t));
            pipe.InitBuffer(outBf16Q, 1, this->headDim * sizeof(bfloat16_t));
            pipe.InitBuffer(cosInQ, 1, this->halfDim * sizeof(float));
            pipe.InitBuffer(copyVQueue, 1, this->headDim * sizeof(bfloat16_t));
            // workF32 layout (all halfDim-sized slots, 64B-aligned for headDim % 32 == 0):
            //   [0]: cosF32
            //   [1]: sinF32
            //   [2]: x1
            //   [3]: x2
            //   [4]: t1
            //   [5]: t2
            //   [6]: r1
            //   [7]: r2
            pipe.InitBuffer(workF32, 8u * this->halfDim * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if (this->workCount == 0u || this->headDim == 0u || this->headDim > kRopeMaxHeadDim) {
            return;
        }
        const uint32_t D = this->headDim;
        const uint32_t H = this->halfDim;
        const uint32_t nQ = this->numQHeads;
        const uint32_t nKV = this->numKvHeads;
        const uint32_t hpt = this->headsPerTok;

        AscendC::LocalTensor<float> base = workF32.Get<float>();
        AscendC::LocalTensor<float> cosF32 = base[0u * H];
        AscendC::LocalTensor<float> sinF32 = base[1u * H];
        AscendC::LocalTensor<float> x1 = base[2u * H];
        AscendC::LocalTensor<float> x2 = base[3u * H];
        AscendC::LocalTensor<float> t1 = base[4u * H];
        AscendC::LocalTensor<float> t2 = base[5u * H];
        AscendC::LocalTensor<float> r1 = base[6u * H];
        AscendC::LocalTensor<float> r2 = base[7u * H];

        uint32_t cachedTok = 0xFFFFFFFFu;
        int64_t curSlot = 0;
        bool curActive = true;

        for (uint32_t i = 0; i < this->workCount; ++i) {
            const uint32_t w = this->firstWork + i;
            const uint32_t tok = w / hpt;
            const uint32_t head = w - tok * hpt;

            if (tok != cachedTok) {
                cachedTok = tok;
                curActive = (this->hasActive == 0u) ? true : (activeGm.GetValue(tok) != 0u);
                if (curActive) {
                    const int64_t pos = posGm.GetValue(tok);
                    curSlot = slotGm.GetValue(tok);
                    const uint64_t csOff = static_cast<uint64_t>(pos) * H;

                    AscendC::LocalTensor<float> cIn = cosInQ.AllocTensor<float>();
                    AscendC::DataCopy(cIn, cosGm[csOff], H);
                    cosInQ.EnQue(cIn);
                    AscendC::LocalTensor<float> cDeq = cosInQ.DeQue<float>();
                    AscendC::Adds(cosF32, cDeq, 0.0f, H);
                    cosInQ.FreeTensor(cDeq);

                    AscendC::LocalTensor<float> sIn = cosInQ.AllocTensor<float>();
                    AscendC::DataCopy(sIn, sinGm[csOff], H);
                    cosInQ.EnQue(sIn);
                    AscendC::LocalTensor<float> sDeq = cosInQ.DeQue<float>();
                    AscendC::Adds(sinF32, sDeq, 0.0f, H);
                    cosInQ.FreeTensor(sDeq);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            if (head < nQ) {
                const uint64_t qOutOff =
                    (static_cast<uint64_t>(tok) * nQ + head) * D;
                if (!curActive) {
                    AscendC::Duplicate(r1, 0.0f, H);
                    AscendC::LocalTensor<bfloat16_t> zOut = outBf16Q.AllocTensor<bfloat16_t>();
                    AscendC::Cast(zOut[0], r1, AscendC::RoundMode::CAST_RINT, H);
                    AscendC::Cast(zOut[H], r1, AscendC::RoundMode::CAST_RINT, H);
                    outBf16Q.EnQue(zOut);
                    AscendC::LocalTensor<bfloat16_t> zDeq = outBf16Q.DeQue<bfloat16_t>();
                    AscendC::DataCopy(qOutGm[qOutOff], zDeq, D);
                    outBf16Q.FreeTensor(zDeq);
                    continue;
                }
                const uint64_t qInOff =
                    static_cast<uint64_t>(tok) * this->qRowStride +
                    static_cast<uint64_t>(head) * D;
                AscendC::LocalTensor<bfloat16_t> qLoc = inBf16Q.AllocTensor<bfloat16_t>();
                AscendC::DataCopy(qLoc, qInGm[qInOff], D);
                inBf16Q.EnQue(qLoc);
                AscendC::LocalTensor<bfloat16_t> qDeq = inBf16Q.DeQue<bfloat16_t>();
                AscendC::Cast(x1, qDeq[0], AscendC::RoundMode::CAST_NONE, H);
                AscendC::Cast(x2, qDeq[H], AscendC::RoundMode::CAST_NONE, H);
                inBf16Q.FreeTensor(qDeq);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(t1, x1, cosF32, H);
                AscendC::Mul(t2, x2, sinF32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(r1, t1, t2, H);

                AscendC::Mul(t1, x2, cosF32, H);
                AscendC::Mul(t2, x1, sinF32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(r2, t1, t2, H);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<bfloat16_t> qOutLoc = outBf16Q.AllocTensor<bfloat16_t>();
                AscendC::Cast(qOutLoc[0], r1, AscendC::RoundMode::CAST_RINT, H);
                AscendC::Cast(qOutLoc[H], r2, AscendC::RoundMode::CAST_RINT, H);
                outBf16Q.EnQue(qOutLoc);
                AscendC::LocalTensor<bfloat16_t> qOutDeq = outBf16Q.DeQue<bfloat16_t>();
                AscendC::DataCopy(qOutGm[qOutOff], qOutDeq, D);
                outBf16Q.FreeTensor(qOutDeq);
            } else {
                if (!curActive || curSlot < 0) {
                    continue;
                }
                const uint32_t kvH = head - nQ;
                const uint64_t kvCacheOff =
                    (static_cast<uint64_t>(curSlot) * nKV + kvH) * D;
                const uint64_t kInOff =
                    static_cast<uint64_t>(tok) * this->kRowStride +
                    static_cast<uint64_t>(kvH) * D;
                const uint64_t vInOff =
                    static_cast<uint64_t>(tok) * this->vRowStride +
                    static_cast<uint64_t>(kvH) * D;

                // Direct V scatter (MTE2 -> UB -> MTE3)
                AscendC::LocalTensor<bfloat16_t> vLoc = copyVQueue.AllocTensor<bfloat16_t>();
                AscendC::DataCopy(vLoc, vInGm[vInOff], D);
                copyVQueue.EnQue(vLoc);
                AscendC::LocalTensor<bfloat16_t> vDeq = copyVQueue.DeQue<bfloat16_t>();
                AscendC::DataCopy(vCacheGm[kvCacheOff], vDeq, D);
                copyVQueue.FreeTensor(vDeq);

                // Fused RoPE(K) + K scatter into paged cache
                AscendC::LocalTensor<bfloat16_t> kLoc = inBf16Q.AllocTensor<bfloat16_t>();
                AscendC::DataCopy(kLoc, kInGm[kInOff], D);
                inBf16Q.EnQue(kLoc);
                AscendC::LocalTensor<bfloat16_t> kDeq = inBf16Q.DeQue<bfloat16_t>();
                AscendC::Cast(x1, kDeq[0], AscendC::RoundMode::CAST_NONE, H);
                AscendC::Cast(x2, kDeq[H], AscendC::RoundMode::CAST_NONE, H);
                inBf16Q.FreeTensor(kDeq);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(t1, x1, cosF32, H);
                AscendC::Mul(t2, x2, sinF32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(r1, t1, t2, H);

                AscendC::Mul(t1, x2, cosF32, H);
                AscendC::Mul(t2, x1, sinF32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(r2, t1, t2, H);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::LocalTensor<bfloat16_t> kOutLoc = outBf16Q.AllocTensor<bfloat16_t>();
                AscendC::Cast(kOutLoc[0], r1, AscendC::RoundMode::CAST_RINT, H);
                AscendC::Cast(kOutLoc[H], r2, AscendC::RoundMode::CAST_RINT, H);
                outBf16Q.EnQue(kOutLoc);
                AscendC::LocalTensor<bfloat16_t> kOutDeq = outBf16Q.DeQue<bfloat16_t>();
                AscendC::DataCopy(kCacheGm[kvCacheOff], kOutDeq, D);
                outBf16Q.FreeTensor(kOutDeq);
            }
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inBf16Q;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outBf16Q;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> cosInQ;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, 1> copyVQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> workF32;

    AscendC::GlobalTensor<bfloat16_t> qInGm;
    AscendC::GlobalTensor<bfloat16_t> kInGm;
    AscendC::GlobalTensor<bfloat16_t> vInGm;
    AscendC::GlobalTensor<int64_t> posGm;
    AscendC::GlobalTensor<int64_t> slotGm;
    AscendC::GlobalTensor<float> cosGm;
    AscendC::GlobalTensor<float> sinGm;
    AscendC::GlobalTensor<uint8_t> activeGm;
    AscendC::GlobalTensor<bfloat16_t> kCacheGm;
    AscendC::GlobalTensor<bfloat16_t> vCacheGm;
    AscendC::GlobalTensor<bfloat16_t> qOutGm;

    uint32_t tokens = 0;
    uint32_t numQHeads = 0;
    uint32_t numKvHeads = 0;
    uint32_t headDim = 0;
    uint32_t halfDim = 0;
    uint32_t qRowStride = 0;
    uint32_t kRowStride = 0;
    uint32_t vRowStride = 0;
    uint32_t hasActive = 0;
    uint32_t headsPerTok = 0;
    uint32_t firstWork = 0;
    uint32_t workCount = 0;
};

extern "C" __global__ __aicore__ void tp_rope_kv_cache_bf16(
    GM_ADDR q_in, GM_ADDR k_in, GM_ADDR v_in,
    GM_ADDR positions, GM_ADDR slot_mapping,
    GM_ADDR cos_cache, GM_ADDR sin_cache,
    GM_ADDR active,
    GM_ADDR k_cache, GM_ADDR v_cache, GM_ADDR q_out,
    uint32_t tokens, uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim,
    uint32_t q_row_stride, uint32_t k_row_stride, uint32_t v_row_stride, uint32_t has_active)
{
    RopeKvCacheBf16Fused op;
    op.Init(q_in, k_in, v_in, positions, slot_mapping, cos_cache, sin_cache, active,
            k_cache, v_cache, q_out, tokens, num_q_heads, num_kv_heads, head_dim,
            q_row_stride, k_row_stride, v_row_stride, has_active);
    op.Process();
}
