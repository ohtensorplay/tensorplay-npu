# The transformer hot path, three alternating passes

Realistic shapes: hidden width 4096, 2048-long sequences, 32 heads of width
128, and the batch shapes a transformer actually feeds each operator.  The
two sides never share a process, because a backend that has run the other
backend's kernels launches its own work about three times slower for the
rest of the process.  Each round runs one side start to finish; three
rounds alternate, and every number below is that operator's median over
its rounds.  The spread columns are the largest over the smallest reading
within one side, so a reader can see how far the raw samples moved.

Where both backends reach the same fused device kernel the two sides land
on the same number, and no entry point can beat it: the work is the
hardware.  The rows this side wins are the ones where the entry point
differs: a normalisation that folds its scale, a loss that folds its
log-softmax, a causal attention that compresses the mask once instead of
materialising it per call.

A working set that sits at the cache boundary moves by several times between
rounds on both sides; such a row is marked unsteady and left out of the
ahead/behind counters, because a ratio built on it would describe the
allocation luck, not the backend.

- measured on both sides: **32**
- of those, steady over the rounds on both sides: **30**
- faster than the reference by more than 5%: **5**
- within +-5%: **24**
- slower than the reference: **1**
- geometric-mean speedup (steady rows): **1.14x**

| operator | TP ms | reference ms | ratio | TP spread | reference spread | match |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| rms_norm fp16 8192x4096 | 0.1281 | 2.1930 | 17.12x | 1.01 | 1.05 | pass |
| mul fp16 8192x4096 | 0.0774 | 0.2038 | 2.63x | 1.64 | 4.44 | pass, unsteady |
| cross_entropy_loss fp16 4096x32000 | 1.6617 | 3.7282 | 2.24x | 1.00 | 1.00 | pass |
| group_norm fp16 4x32x64x64 | 0.0303 | 0.0354 | 1.17x | 1.13 | 1.12 | pass |
| sdpa causal fp16 1x32x2048x128 | 0.3470 | 0.3915 | 1.13x | 1.02 | 1.02 | pass |
| mv fp16 4096x4096 | 0.0895 | 0.0980 | 1.09x | 1.01 | 1.03 | pass |
| addmm fp16 8192x4096x4096 | 1.1330 | 1.1467 | 1.01x | 1.03 | 1.06 | pass |
| outer fp16 4096 | 0.0290 | 0.0293 | 1.01x | 1.02 | 1.02 | pass |
| nll_loss fp16 4096x32000 | 1.9903 | 1.9955 | 1.00x | 1.00 | 1.00 | pass |
| mse_loss fp16 8192x4096 | 0.0822 | 0.0823 | 1.00x | 1.01 | 1.01 | pass |
| matmul fp16 8192x4096x4096 | 1.1681 | 1.1686 | 1.00x | 1.02 | 1.04 | pass |
| topk fp16 8192x32000 | 10.8648 | 10.8659 | 1.00x | 1.00 | 1.00 | pass |
| _softmax fp16 8192x4096 | 0.1983 | 0.1982 | 1.00x | 1.00 | 1.00 | pass |
| mm fp16 8192x4096x4096 | 1.1625 | 1.1612 | 1.00x | 1.15 | 1.05 | pass |
| layer_norm fp16 8192x4096 | 0.3250 | 0.3247 | 1.00x | 1.00 | 1.00 | pass |
| softmax fp16 8192x4096 | 0.1984 | 0.1981 | 1.00x | 1.00 | 1.00 | pass |
| log_softmax fp16 8192x4096 | 0.1947 | 0.1944 | 1.00x | 1.00 | 1.00 | pass |
| argmax fp16 8192x32000 | 1.5742 | 1.5713 | 1.00x | 1.00 | 1.00 | pass |
| native_layer_norm fp16 8192x4096 | 0.3255 | 0.3248 | 1.00x | 1.00 | 1.00 | pass |
| gelu fp16 8192x4096 | 0.1412 | 0.1408 | 1.00x | 1.00 | 1.00 | pass |
| bmm fp16 32x1024x1024x64 | 0.0267 | 0.0267 | 1.00x | 1.01 | 1.05 | pass |
| embedding_dense_backward fp16 8192x4096 | 1.5620 | 1.5568 | 1.00x | 1.09 | 1.04 | pass |
| sdpa fp32 4x16x1024x64 | 0.3721 | 0.3708 | 1.00x | 1.00 | 1.01 | pass |
| l1_loss fp16 8192x4096 | 0.1011 | 0.1006 | 0.99x | 1.00 | 1.00 | pass |
| sdpa fp16 1x32x2048x128 | 0.5032 | 0.5004 | 0.99x | 1.01 | 1.00 | pass |
| silu fp16 8192x4096 | 0.0892 | 0.0886 | 0.99x | 1.00 | 1.01 | pass |
| sdpa mask fp16 1x32x2048x128 | 0.5733 | 0.5686 | 0.99x | 1.01 | 1.01 | pass |
| linear fp16 8192x4096x4096 | 1.1467 | 1.1316 | 0.99x | 1.03 | 1.03 | pass |
| embedding fp16 8192x4096 | 0.0296 | 0.0291 | 0.99x | 1.04 | 1.01 | pass |
| baddbmm fp16 32x1024x1024x64 | 2.4289 | 2.3946 | 0.99x | 1.08 | 1.02 | pass |
| dot fp16 4096 | 0.0237 | 0.0216 | 0.91x | 1.06 | 1.09 | pass |
| add fp16 8192x4096 | 0.1196 | 0.1020 | 0.85x | 3.70 | 3.58 | pass, unsteady |

## Reading the table

The rows that read 1.00x are the ones where both entry points end in the same
fused device kernel: softmax, log-softmax, layer normalisation, the prompt
attention at its non-causal and mask shapes, the batched products, topk.  The
work there is the kernel, so an entry point can only match it, and matching is
the ceiling.

The rows that read above 1.05x are the ones where this side's entry point
differs from the reference's: the normalisation that folds its scale reaches
17x, the loss that folds its log-softmax reaches 2.2x, the causal attention
that compresses the mask once instead of materialising it per call reaches
1.13x, and the batched product that folds its four-dimensional operands to
three reaches 1.01x.

The one row below 0.95x is `dot` on a 4096-element vector, 23.7us against
21.6us: at that size the whole call is the launch itself, and the 2us is the
difference between the two launch paths, not the work.

The two `unsteady` rows sit on a working set of three 64MB operands, which is
the cache boundary on this device.  Both sides swing by three to four times
between rounds there (the reference's own readings move from 0.056ms to
0.223ms), so their ratio follows the allocation, not the backend, and they are
left out of the counters above.
