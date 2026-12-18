<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fused MLA query storage

`MLAStorage.projection` covers the fused `FusedMLAQUpProjRopeQuant.run`
and `backward_linear` calls with their respective entry states. The row
release is zero for BF16. `forward_storage` and `backward_storage` prove
valid releases, peak and remaining bytes for `FusedMLAQUpProjFunction`.
The extractor observes actual normalization, table expansion, projection,
row release, rotation and backward calls. It checks the seven saved operands
and runs batch sizes one and three, BF16 and MXFP8, with and without fused
accumulation.

Entry includes the original BF16 input, gamma, rotary tables, weights,
any preallocated FP32 main gradient and other live storage. Reshapes and
detaches alias contiguous inputs. A batch larger than one materializes both
expanded BF16 tables. RMSNorm saves one FP32 reciprocal per token and the
normalized activation. MXFP8 retains only its column plane after projection.
Each normalized or weight plane includes one byte per element and 512 bytes
of padded scales per 128 × 128 tile. The wrapper's query has two FP8
planes with one scale per 32 elements and no scale padding.

The extra forward peak is the normalization allocation plus the larger of
its workspace and the two new tables, query and projection workspace.
Backward starts with the query and all saves still live plus a fresh BF16
query gradient. Rotation is in-place. The linear backward returns a BF16
activation gradient and, without fusion, a BF16 weight gradient. Norm
backward allocates input and gamma gradients before releasing its incoming
activation gradient and saves. `backwardExtra` compares these three peaks.

The proofs assume one rank, valid block-aligned query shapes, dense buffers,
no delayed computation, no higher-order graph or further saved references,
and no new weight layout. Native workspaces coexist with the stated live
operands and results. Any fused accumulation returns no separate weight
gradient storage. Incoming gradients and the caller's inputs and outputs
remain live. The model excludes allocator reservation and graph metadata.
