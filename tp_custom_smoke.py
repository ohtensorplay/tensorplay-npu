import tensorplay as tp
import tensorplay_npu

tensorplay_npu.load()
print("backend loaded")

LIB = "/home/developer/Ascend/cann-9.1.0/vendors/customize/op_api/lib/libcust_opapi.so"
tensorplay_npu.load_custom_ops(LIB)
print("custom ops loaded")

# fp16 path through aclnnAddCustom
x = tp.ones(128, dtype=tp.float16, device="npu") * 3
y = tp.full((128,), 4, dtype=tp.float16, device="npu")
print("dtypes:", x.dtype, y.dtype, "shapes:", x.shape, y.shape)
z = x + y
print("fp16 x+y =", z.cpu().tolist()[:4], "... (expect 7)")

# fp32 path through aclnnAddCustom
a = tp.full((256,), 1.5, dtype=tp.float32, device="npu")
b = tp.full((256,), 2.25, dtype=tp.float32, device="npu")
c = a + b
print("fp32 a+b =", c.cpu().tolist()[:4], "... (expect 3.75)")

# alpha != 1 must keep using the toolkit operator (no custom path)
d = tp.full((128,), 1, dtype=tp.float16, device="npu")
e = tp.add(d, d, alpha=2)
print("alpha=2  =", e.cpu().tolist()[:4], "... (expect 3, toolkit aclnnAdd)")

assert z.cpu().tolist()[0] == 7
assert abs(c.cpu().tolist()[0] - 3.75) < 1e-6
assert e.cpu().tolist()[0] == 3
print("ALL CUSTOM-OP CHECKS PASSED")
