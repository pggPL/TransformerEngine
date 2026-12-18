<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNorm and RMSNorm storage

[NormsMemory.lean](NormsMemory.lean) counts live tensor storage in bytes.
Let `m` be the product of leading dimensions, `n` the product of normalized
dimensions, `k = 2` for LayerNorm and `1` for RMSNorm. For compute width
`d` (4 in FP32 or 2 with BF16 autocast), write `A = m n d`, `P = n d`
and `R = 4 m k`. Let `X` be `A` when casting or dequantizing the input,
otherwise zero.

| Quantity | Bytes |
| --- | --- |
| Entry | Other resident storage + original input + `4 n k` parameter bytes |
| Forward peak above entry | `A + X + R + forward scratch`, plus `k P` under autocast |
| Forward retained above entry | Output `A`, plus `X + R` only during training |
| Backward entry | Forward exit + incoming gradient |
| Backward peak above its entry | `A + k P + backward scratch`, plus `P` under autocast and `A` for a quantized incoming gradient |
| Backward exit during training | Entry + output + incoming gradient + `A + k P` |

The incoming gradient has compute dtype or uses supplied packed bytes.
The original input is FP32 or uses supplied packed bytes. Packed sizes
include all distinct data and metadata buffers. Inference has no backward
work or incoming gradient. Caller storage, parameters, output and incoming
gradient stay live. Gradients are counted at the fuser return before
autograd casts or accumulates them. Saved tensors expire after one backward.

[memory.py](memory.py) executes the public and basic classes, including
the single-op fuser, tensor views and context save/restore. It assigns
fresh storage tokens to conversions and native outputs, keeps tokens
across views, and frees temporaries absent from the returned or saved
sets. Both execution modes use contiguous inputs, shapes `(2,15)` and
`(2,3,5)`, and one or two normalized axes. The constructor uses default
gamma initialization. Lean treats the resulting schedules symbolically.

The two theorems prove validity, peaks and end storage for those schedules.
Native contracts supply fresh outputs, FP32 row statistics even in
inference and workspace sizes. The model assumes conversion without extra
scratch and native scratch simultaneous with all outputs. Upper bounds
on those allocations give peak bounds under [LayerMemory.covers](../../LayerMemory.lean).
CPU offload, extra output quantization, allocator overhead, caching and
Dynamo lifetime changes are outside the accounting.
