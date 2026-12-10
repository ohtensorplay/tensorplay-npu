// Micro-probe for CompareScalar + Select semantics on 64 aligned lanes.
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void tp_sel_probe(GM_ADDR x, GM_ADDR outA, GM_ADDR outB)
{
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> work;
    pipe.InitBuffer(inq, 1, 64 * sizeof(float));
    pipe.InitBuffer(work, 2 * 64 * sizeof(float) + 64);
    AscendC::LocalTensor<float> a = work.Get<float>();
    AscendC::LocalTensor<float> b = a[64];
    AscendC::LocalTensor<uint8_t> mask = a[128].template ReinterpretCast<uint8_t>();

    if (AscendC::GetBlockIdx() != 0) return;
    AscendC::LocalTensor<float> xl = inq.AllocTensor<float>();
    AscendC::DataCopy(xl, ((AscendC::GlobalTensor<float>*)nullptr == nullptr
                               ? *reinterpret_cast<AscendC::GlobalTensor<float>*>(&x)
                               : *reinterpret_cast<AscendC::GlobalTensor<float>*>(&x)),
                      64);
    inq.EnQue(xl);
    AscendC::LocalTensor<float> xv = inq.DeQue<float>();

    AscendC::Duplicate(a, 1.0f, 64);
    AscendC::Duplicate(b, 2.0f, 64);
    AscendC::CompareScalar(mask, xv, 0.0f, AscendC::CMPMODE::LE, 64);
    AscendC::LocalTensor<float> outA = inq.AllocTensor<float>();
    AscendC::LocalTensor<float> outB = inq.AllocTensor<float>();
    AscendC::Select(outA, mask, a, b, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
    AscendC::Select(outB, mask, b, a, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
    AscendC::DataCopy(*reinterpret_cast<AscendC::GlobalTensor<float>*>(&outA), outA, 64);
    AscendC::DataCopy(*reinterpret_cast<AscendC::GlobalTensor<float>*>(&outB), outB, 64);
}
