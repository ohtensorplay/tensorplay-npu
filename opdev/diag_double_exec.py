import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()

a = [tp.full((4, 4), 1.0, dtype=tp.float16, device="npu") for _ in range(4)]
b = [tp.full((4, 4), 2.0, dtype=tp.float16, device="npu") for _ in range(4)]
a[0].cpu()  # flush creation launches
print("before add:", a[0].cpu().tolist()[0][0])
tp._foreach_add_(a, b, alpha=1.0)
a[0].cpu()  # flush the add
print("read1:", a[0].cpu().tolist()[0][0])
a[0].cpu()
print("read2:", a[0].cpu().tolist()[0][0])
