import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()

# 1. Pure H2D/D2H memcpy roundtrip (no kernel launch).
t_cpu = tp.arange(5)
t_npu = t_cpu.to("npu")
back = t_npu.cpu()
print("memcpy roundtrip:", back.tolist())

# 2. Kernel launch on the device: ones writes 1.0 via fill.
t2 = tp.ones(5, dtype=tp.float16, device="npu")
print("ones:", t2.cpu().tolist())

# 3. Kernel launch on the memcpy'd buffer.
t3 = t_npu + 1.0
print("add 1.0:", t3.cpu().tolist())
