<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# L2Normalization and Quantize storage

[ConversionsMemory.lean](ConversionsMemory.lean) proves validity, peak
and exit bytes for forward and backward in each extracted schedule.
Entry includes the original input and other resident bytes. Backward
starts from forward exit plus the incoming gradient. The caller retains
input, output and incoming gradient through one backward. Inference has
no incoming gradient or backward work.

For L2Normalization let `A = rows × columns × element bytes` and
`R = 4 × rows`. A quantized input adds a fresh dense copy `X = A`.
A dense input has `X = 0`.

| Quantity | Additional bytes |
| --- | --- |
| Forward peak over entry | `A + X + forward scratch`, plus `R` during training |
| Forward exit over entry | `A`, plus `X + R` during training |
| Training backward peak over backward entry | `A + backward scratch`, plus `A` if the incoming gradient needs dequantization |
| Training backward exit over forward entry | Output `A`, incoming gradient, input gradient `A` |

Quantize adds the supplied packed output or gradient bytes and scratch only
when the corresponding quantizer runs. The packed storage survives the call.
Bypass returns an alias with zero additional bytes. No tensor is saved for
backward. All packed sizes include distinct data and metadata buffers.

[memory.py](memory.py) replays the [value profiles](README.md) with the
[same storage tracer as Norms](../Norms/memory.py) for L2, and checks
quantizer calls against returned identities. The L2 JIT helpers, quantizer
factory and casts are child contracts. They supply fresh results, a saved
FP32 inverse norm only for training L2, and scratch simultaneous with the
results. Dequantization needs only its output buffer. Bounds on these costs
give upper bounds under [LayerMemory.covers](../../LayerMemory.lean).
The model excludes JIT warmup, offload, recipe state updates, allocator
overhead, graph rewrites and gradient accumulation.
