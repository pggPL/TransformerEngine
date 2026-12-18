<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Sparse attention storage

[memory.py](memory.py) extracts the order of three phases and the saved
storage of the cuDNN and Triton autograd functions. It also checks the split,
mask, contiguous copies, attention concatenation and native gradient outputs.
[SparseMemory.lean](SparseMemory.lean) compares schedules using those saves
with independent byte formulas. The phases run A, B, C and backward runs
C, B, A. This is a specified training schedule. It does not derive a PyTorch
engine execution order.

| Layer | A | B | C |
| --- | --- | --- | --- |
| Compressor | Fused projection | Contiguous KV and gate, compression, optional packed mask | RMSNorm |
| Indexer | Weighted Compressor | Index projections, rotations and contiguous weights | Discrete selection |
| DSv4Attention | Layout, prefixes, Q, KV, compression and optional indexing | Sparse attention | Inverse rotation, grouped projection and output |

## Reading a profile

Sizes count distinct device storage in bytes. Entry includes inputs and
`baseline` for parameters, warm RoPE caches and other resident storage.
The caller holds inputs, outputs and incoming cotangents throughout backward.

- Forward peak is `entry + forwardExtra`. Exit is `entry + output + tape`.
  Each phase contributes outputs, saved tensors and locals. Locals expire
  at forward exit, except `ab` which expires after B.
- Backward starts at forward exit plus `incoming`. The peak increment is
  `backwardExtra - tape`. Each phase releases its saves after use.
  `cb` and `ba` are intermediate gradients consumed by the next phase.
  Exit contains entry, output, incoming cotangents and final gradients.
- `paramsA/B/C` specify fresh parameter gradients, excluding preallocated
  buffers already in the baseline. Each `Work` gives the phase peak in
  excess of simultaneous live inputs and new phase allocations. It covers
  internal child temporaries, casts, gradient joins, masks and index
  preparation. The equations are exact under these phase contracts. Using
  upper bounds for scratch gives a budget for this schedule.

## Storage assumptions

Assume contiguous BF16 activations, FP32 APE and sink parameters, valid
dimensions with multiple tokens, and INT32 prefixes and indices. The
Compressor splits a shared projection. Its returned weights keep the entire
allocation alive. KV and gate each need a contiguous copy. RMSNorm retains
its BF16 input and one FP32 statistic per compressed row. Packed masking
uses one saved Boolean per row plus one local Boolean per row.

The Indexer releases the shared projection after copying its weights.
Without context only indices survive and backward is empty. With context
assume gradients for query, key and weights. Triton rotates a copy except
for the main query. Each rotation saves separate FP32 cosine and sine
tables. Prefixes alias the existing storage.

DSv4 counts the optional physical SBHD repack, concatenated KV, prepared
window and compressed slots, FP32 LSE, attention output and output projection
inputs. `normTape` covers remaining Q and KV normalization saves, assuming
the original split projection can expire at forward exit. Auxiliary context
keeps detached teachers by alias, plus indexer tensors. Its detached inputs
produce no shared gradients. The model excludes cache growth, higher-order
gradients, allocator reservation and concurrent streams.
