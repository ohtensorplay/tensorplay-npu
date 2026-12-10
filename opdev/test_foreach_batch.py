"""Correctness checks for the batched foreach_copy_ fast path."""
import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()

# 1. fp16 batch, uniform shapes: the batched-memcpy fast path.
srcs = [tp.full((16, 16), float(i), dtype=tp.float16, device="npu") for i in range(5)]
dsts = [tp.zeros((16, 16), dtype=tp.float16, device="npu") for _ in range(5)]
tp._foreach_copy_(dsts, srcs)
for i, (d, s) in enumerate(zip(dsts, srcs)):
    assert d.cpu().tolist()[0][0] == s.cpu().tolist()[0][0], f"fp16 entry {i}"
print("fp16 batch copy: OK")

# 2. fp32 batch, mixed shapes.
srcs32 = [tp.full((4, 4), 1.5, dtype=tp.float32, device="npu"),
          tp.full((64,), 2.5, dtype=tp.float32, device="npu"),
          tp.full((8, 8), 3.5, dtype=tp.float32, device="npu")]
dsts32 = [tp.zeros_like(t) for t in srcs32]
tp._foreach_copy_(dsts32, srcs32)
for i, (d, s) in enumerate(zip(dsts32, srcs32)):
    assert abs(d.cpu().flatten().tolist()[0] - s.cpu().flatten().tolist()[0]) < 1e-6, f"fp32 entry {i}"
print("fp32 mixed-shape batch copy: OK")

# 3. Non-contiguous source: must still be correct through the fallback.
base = tp.arange(64, dtype=tp.float32, device="npu").view(8, 8)
strided_src = [base[::2, ::2], base[:, 1:7]]
dsts_nc = [tp.zeros((4, 4), dtype=tp.float32, device="npu"),
           tp.zeros((8, 6), dtype=tp.float32, device="npu")]
tp._foreach_copy_(dsts_nc, strided_src)
for d, s in zip(dsts_nc, strided_src):
    assert (d.cpu() == s.cpu()).all(), "non-contiguous copy mismatch"
print("non-contiguous fallback copy: OK")

# 4. foreach_add through the fused path.
a = [tp.full((4, 4), 1.0, dtype=tp.float16, device="npu") for _ in range(4)]
b = [tp.full((4, 4), 2.0, dtype=tp.float16, device="npu") for _ in range(4)]
print("after full: a[0]=", a[0].cpu().tolist()[0][0], " b[0]=", b[0].cpu().tolist()[0][0])
tp._foreach_add_(a, b, alpha=1.0)
print("after add:  a[0]=", a[0].cpu().tolist()[0][0])
for i, t in enumerate(a):
    got = t.cpu().tolist()[0][0]
    print(f"foreach_add entry {i}: got {got}, expect 3.0")
    assert got == 3.0, "foreach_add mismatch"
print("foreach_add fused: OK")

print("ALL FOREACH CHECKS PASSED")
