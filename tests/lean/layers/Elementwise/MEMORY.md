<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Elementwise memory

[memory.py](memory.py) runs the dense eager paths in [README.md](README.md).
It checks output and gradient identity, the saved dropout mask and the in-place
scaling of the unfused mask. [ElementwiseMemory.lean](ElementwiseMemory.lean)
proves valid release counts, both peaks and end storage for each observed route.

Use bytes throughout. Entry storage is `other + x`, plus `bias` for Bias.
For dense tensors `x` is element count times bytes per element. `bias` is the
last dimension times bytes per element. Assume matching input, output and
gradient dtypes. Each peak equals stage entry storage plus the corresponding
quantity below. Backward starts with forward end storage plus a fresh incoming
cotangent of size `x`.

| Path | Extra forward peak | Held after forward | Extra backward peak | Fresh gradients |
| --- | --- | --- | --- | --- |
| ConstantScale | `x` | `x` | `x` | `x` |
| Bias, rank one | `x` | `x` | `bias` | `bias` |
| Bias, reduction | `x` | `x` | `bias + reduce` | `bias` |
| Bias, joint quantization | `x` | `x` | `bias + quant + bgrad` | `bias + quant` |
| Dropout evaluation | 0 | 0 | 0 | 0 |
| Dropout unfused | `x + max(sample, x)` | `2x` | `x` | `x` |
| Dropout fused | `x + mask + fwd` | `x + mask` | `x + bwd` | `x` |

Evaluation aliases the input and cotangent. Bias passes the cotangent through
unless the joint kernel returns fresh quantized storage. `quant` includes its
private metadata. Dropout releases the mask after backward. The caller retains
inputs, output, incoming gradient and returned gradients. Scratch for sampling
and native kernels is supplied separately. Elementwise multiplications, copies
and in-place scaling assume no additional scratch. Offload, compilation,
autograd accumulation and allocator reservation are outside this model.
