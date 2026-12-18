<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Activation memory

[memory.py](memory.py) runs the eager methods for the 19 exports in
[README.md](README.md). It records fresh symbolic storage and final references
in CPython, checks identity of saved inputs and groups identical traces.
[ActivationsMemory.lean](ActivationsMemory.lean) checks that every release is
valid and proves both peaks and final storage for all nine trace families.

Use bytes throughout. For contiguous FP32 inputs `x` is four times the element
count and `y` is the output payload, half of `x` for a gated native operation.
The caller holds the input, any extra gate (`x`) or row scales (`row`), and
`other` persistent storage. The forward peak adds `forwardExtra` to this baseline.
Forward retains the output and, when selected, the private quantized `cache`.
Unquantized saved inputs alias the originals. The backward peak adds a fresh
output-sized cotangent and `backwardExtra` to forward end storage. At exit the
cache is gone. The caller retains the original buffers, output, cotangent, input
gradient and any gate or requested scale gradient.

| Operation | Extra forward bytes | Extra backward bytes |
| --- | --- | --- |
| Native, ordinary layout | `y + fwd` | `x + bwd` |
| With cache | `y + max(fwd, cache + encode)` | `x + max(decode, x + bwd)` |
| Block interleaved | `x + y + fwd` | `2x + max(bwd, x)` |
| Block interleaved with cache | `x + y + max(fwd, cache + encode)` | `x + max(decode, x + max(bwd, x))` |
| Native scaled | `y + fwd` | `x + bwd` plus `row` if requested |
| SiLUGate | `2x` | `5x` |
| ScaledTanhSReLU | `4x` | `6x`, or `max(6x, 4x + row + reduce)` with scale gradient |

The model assumes dense outputs and gradients, an enabled backward pass,
eager CPython reference lifetimes, faithful saves, aliasing views and casts to
the current dtype, materialized contiguous transposes, and one fresh result per
elementwise operation. The block trace uses three blocks per half, size two.
The caller supplies distinct native scratch sizes for forward, backward,
quantization, dequantization and reduction. `cache` includes its private metadata.
Persistent quantizer state belongs to `other`. The model excludes compilation,
offload, grouped MLP fusion, autograd accumulation and allocator reservation.
