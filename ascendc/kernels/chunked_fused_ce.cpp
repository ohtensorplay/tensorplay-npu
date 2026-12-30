// Online-LogSumExp chunked Cross-Entropy reduction kernel for AscendC Vector cores.
//
// Consumes a Cube-produced logits tile ``logits_chunk[rows, chunk_v]`` (FP32) and
// updates per-row ``(running_max, running_sumexp, target_logit)`` in a single UB
// pass so huge vocabularies (e.g. 248K tokens) never materialize a full
// ``[rows, vocab_size]`` tensor across the Cube -> HBM -> Vector boundary.

#include "kernel_operator.h"

constexpr int32_t kCeBufferNum = 2;
constexpr uint32_t kCeTileCols = 1024;
constexpr uint32_t kCeAlign = 8;

__aicore__ inline uint32_t ce_align_up(uint32_t v) { return (v + kCeAlign - 1) / kCeAlign * kCeAlign; }

class ChunkedFusedCeOnline {
public:
    __aicore__ inline ChunkedFusedCeOnline() {}

    __aicore__ inline void Init(GM_ADDR logits_chunk, GM_ADDR targets, GM_ADDR running_max,
                                GM_ADDR running_sumexp, GM_ADDR target_logit,
                                uint32_t rows, uint32_t chunk_v, uint32_t vocab_offset)
    {
        this->chunkV = chunk_v;
        this->vocabOffset = vocab_offset;
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t perBlock = (rows + blockNum - 1) / blockNum;
        this->firstRow = blockIdx * perBlock;
        this->rowCount =
            (this->firstRow >= rows)
                ? 0
                : ((this->firstRow + perBlock > rows) ? (rows - this->firstRow) : perBlock);

        const uint64_t logitsBegin = static_cast<uint64_t>(this->firstRow) * chunk_v;
        const uint64_t logitsSpan = static_cast<uint64_t>(this->rowCount) * chunk_v;
        logitsGm.SetGlobalBuffer((__gm__ float*)logits_chunk + logitsBegin, logitsSpan);
        targetsGm.SetGlobalBuffer((__gm__ int64_t*)targets + this->firstRow, this->rowCount);
        maxGm.SetGlobalBuffer((__gm__ float*)running_max + this->firstRow, this->rowCount);
        sumexpGm.SetGlobalBuffer((__gm__ float*)running_sumexp + this->firstRow, this->rowCount);
        tgtLogitGm.SetGlobalBuffer((__gm__ float*)target_logit + this->firstRow, this->rowCount);

        this->tile = (chunk_v < kCeTileCols) ? chunk_v : kCeTileCols;
        this->stride = ce_align_up(this->tile);
        if (this->rowCount > 0 && this->tile > 0) {
            pipe.InitBuffer(inQueue, kCeBufferNum, this->stride * sizeof(float));
            pipe.InitBuffer(scalarOutQueue, 1, kCeAlign * sizeof(float));
            pipe.InitBuffer(workBuf, 3 * this->stride * sizeof(float));
        }
    }

    __aicore__ inline void WriteScalarGm(AscendC::GlobalTensor<float>& dstGm, uint32_t idx, float val)
    {
        AscendC::LocalTensor<float> outLocal = scalarOutQueue.AllocTensor<float>();
        outLocal.SetValue(0, val);
        AscendC::PipeBarrier<PIPE_ALL>();
        scalarOutQueue.EnQue(outLocal);
        AscendC::LocalTensor<float> outReady = scalarOutQueue.DeQue<float>();
        const AscendC::DataCopyExtParams copyOut{
            static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(dstGm[idx], outReady, copyOut);
        AscendC::PipeBarrier<PIPE_ALL>();
        scalarOutQueue.FreeTensor(outReady);
    }

    __aicore__ inline float ReadScalarGm(AscendC::GlobalTensor<float>& srcGm, uint32_t idx)
    {
        const AscendC::DataCopyExtParams copyIn{
            static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        AscendC::LocalTensor<float> inLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopyPad(inLocal, srcGm[idx], copyIn, pad);
        inQueue.EnQue(inLocal);
        AscendC::LocalTensor<float> ready = inQueue.DeQue<float>();
        AscendC::PipeBarrier<PIPE_ALL>();
        const float val = ready.GetValue(0);
        inQueue.FreeTensor(ready);
        return val;
    }

    __aicore__ inline void Process()
    {
        if (this->rowCount == 0 || this->tile == 0) return;
        const uint32_t stride = this->stride;
        AscendC::LocalTensor<float> shifted = workBuf.Get<float>();
        AscendC::LocalTensor<float> expBuf = shifted[stride];
        AscendC::LocalTensor<float> reduceScratch = expBuf[stride];

        const uint32_t rounds = (this->chunkV + this->tile - 1) / this->tile;
        for (uint32_t r = 0; r < this->rowCount; ++r) {
            const float curMax = ReadScalarGm(maxGm, r);
            const float curSum = ReadScalarGm(sumexpGm, r);
            const int64_t tgt = targetsGm.GetValue(r);
            const uint64_t rowBase = static_cast<uint64_t>(r) * this->chunkV;

            if (tgt >= static_cast<int64_t>(this->vocabOffset) &&
                tgt < static_cast<int64_t>(this->vocabOffset + this->chunkV)) {
                const uint32_t localIdx = static_cast<uint32_t>(tgt - this->vocabOffset);
                const float tVal = ReadScalarGm(logitsGm, static_cast<uint32_t>(rowBase + localIdx));
                WriteScalarGm(tgtLogitGm, r, tVal);
            }

            // Pass 1: find row chunk max in UB via Vector ReduceMax.
            float chunkMax = -3.402823466e+38f;
            for (uint32_t t = 0; t < rounds; ++t) {
                const uint32_t len = (t == rounds - 1) ? (this->chunkV - t * this->tile) : this->tile;
                const uint64_t at = rowBase + static_cast<uint64_t>(t) * this->tile;
                const AscendC::DataCopyExtParams copyIn{
                    static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                const AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};

                AscendC::LocalTensor<float> localIn = inQueue.AllocTensor<float>();
                AscendC::DataCopyPad(localIn, logitsGm[at], copyIn, pad);
                inQueue.EnQue(localIn);
                AscendC::LocalTensor<float> xv = inQueue.DeQue<float>();
                AscendC::ReduceMax<float>(reduceScratch, xv, expBuf, len, false);
                AscendC::PipeBarrier<PIPE_ALL>();
                const float tileMax = reduceScratch.GetValue(0);
                if (tileMax > chunkMax) chunkMax = tileMax;
                inQueue.FreeTensor(xv);
            }

            const float newMax = (chunkMax > curMax) ? chunkMax : curMax;
            float rescaledOld = 0.0f;
            if (curSum > 0.0f) {
                AscendC::Duplicate(reduceScratch, curMax - newMax, kCeAlign);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(reduceScratch, reduceScratch, kCeAlign);
                AscendC::PipeBarrier<PIPE_ALL>();
                rescaledOld = curSum * reduceScratch.GetValue(0);
            }

            // Pass 2: accumulate exp(x - newMax) across the chunk in UB.
            float chunkSum = 0.0f;
            for (uint32_t t = 0; t < rounds; ++t) {
                const uint32_t len = (t == rounds - 1) ? (this->chunkV - t * this->tile) : this->tile;
                const uint64_t at = rowBase + static_cast<uint64_t>(t) * this->tile;
                const AscendC::DataCopyExtParams copyIn{
                    static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                const AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};

                AscendC::LocalTensor<float> localIn = inQueue.AllocTensor<float>();
                AscendC::DataCopyPad(localIn, logitsGm[at], copyIn, pad);
                inQueue.EnQue(localIn);
                AscendC::LocalTensor<float> xv = inQueue.DeQue<float>();
                AscendC::Adds(shifted, xv, -newMax, len);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(expBuf, shifted, len);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum<float>(reduceScratch, expBuf, shifted, len);
                AscendC::PipeBarrier<PIPE_ALL>();
                chunkSum += reduceScratch.GetValue(0);
                inQueue.FreeTensor(xv);
            }

            WriteScalarGm(maxGm, r, newMax);
            WriteScalarGm(sumexpGm, r, rescaledOld + chunkSum);
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kCeBufferNum> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> scalarOutQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> workBuf;
    AscendC::GlobalTensor<float> logitsGm;
    AscendC::GlobalTensor<int64_t> targetsGm;
    AscendC::GlobalTensor<float> maxGm;
    AscendC::GlobalTensor<float> sumexpGm;
    AscendC::GlobalTensor<float> tgtLogitGm;
    uint32_t chunkV = 0;
    uint32_t vocabOffset = 0;
    uint32_t firstRow = 0;
    uint32_t rowCount = 0;
    uint32_t tile = 0;
    uint32_t stride = 0;
};

extern "C" __global__ __aicore__ void tp_chunked_fused_ce_online(
    GM_ADDR logits_chunk, GM_ADDR targets, GM_ADDR running_max, GM_ADDR running_sumexp,
    GM_ADDR target_logit, uint32_t rows, uint32_t chunk_v, uint32_t vocab_offset)
{
    ChunkedFusedCeOnline op;
    op.Init(logits_chunk, targets, running_max, running_sumexp, target_logit, rows, chunk_v,
            vocab_offset);
    op.Process();
}
