<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# DotProductAttention storage

[DPAMemory.lean](DPAMemory.lean) proves both peaks and final live bytes for
the extracted eager route. [memory.py](memory.py) runs the public forward
trace for each backend. It records checkpoint dispatch and the sources of
the two cumulative length tensors. It also executes both length helpers
with instrumented tensors. Weak references record when eager CPython
releases each intermediate.

## Lengths

Let B be the batch size and L = 4(B + 1) the bytes per offset array.
THD supplies both arrays. Full dense lengths use the eager global cache.
A warm call allocates nothing. A cold call adds L permanent bytes with one
key and 2L with two keys. The profiles use equal maxima for self-attention
and distinct maxima for cross-attention.

Dense padding computes two arrays even with a shared input mask. For N
mask bytes, reduction scratch R and scan scratch S, the peak above entry is

```
P(N) = max(N + 8B + R, 16B + S, 20B, 16B + 8)
```

The two helper calls peak at max(P(query), L + P(memory)) and leave 2L
bytes. This assumes one-byte mask elements, int64 reduction and scan,
int32 offsets, storage-free squeeze, and no further scratch. Call the
length setup peak H, permanent cache growth C and fresh noncache offsets Z.

## Backend contract

For the BF16 profile with 8 query heads, 4 KV groups and head dimension
64, Y = 1024 × local query tokens is the output size. X = Y + 1024 × local
KV tokens covers separate Q/K/V. All terms below are bytes. Each selected
backend supplies saved storage A, simultaneous forward and backward scratch
F and D, no-grad scratch U, and checkpoint state K. These exclude the
already counted inputs, offsets, outputs and gradients. Direct execution
retains T = Z or 0 according to the backend contract. Flash runs directly
even when checkpointing is requested.

| Quantity | Direct | Reentrant checkpoint |
| --- | --- | --- |
| Forward peak above entry | max(H, C + Z + Y + A + F) | max(H, C + Z + Y + K + U) |
| Retained above entry | C + Y + A + T | C + Y + K + Z |
| Backward peak above backward entry | X + D | Y + A + max(F, X + D) |

Forward starts with ambient storage plus X. Ambient includes caller masks,
supplied offsets, preexisting cache entries and unrelated live storage.
Backward starts at the end of forward plus Y new cotangent bytes. The
original inputs, output and cotangent remain live. Replay keeps its new
output until backend backward finishes. Final live storage equals forward
entry plus C + 2Y + X. This assumes all three input gradients are fresh
and the graph is released. The `training_bound` theorem also accepts
smaller actual traces under [covers](../../LayerMemory.lean).

The model assumes gradient-enabled valid requests, exact stage contracts
and release at the stated boundaries. Include any internal copies,
communication, RNG and workspace in the backend inputs to the model.
Mixed policies, partially warm caches, head padding, packed QKV, inference,
allocator reservations and asynchronous releases are outside this check.
