<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# DSv4 sparse attention

[extract.py](extract.py) runs the checkout's three Python forwards without
importing PyTorch. It inlines the actual Compressor and Indexer calls inside
DSv4Attention. [Sparse.lean](Sparse.lean) checks their values against
[SparseSpec.lean](SparseSpec.lean) under a contract relating fused projection
slices to independent projections by channel offset and width.

- Compressor covers packed and batched input, either overlap setting and
  optional head weights. With a correct mask and zero-preserving RMSNorm,
  every allocated row past the valid packed prefix is zero. The bound on
  the sum of per-sequence floors uses the allocation and per-sequence
  formula extracted from `_packed_prefixes`.
- Indexer checks Q/K rotation, scoring weights, top-k capping, the cuDNN
  ceiling bound and optional live context. The last selection argument
  denotes the quantity whose reciprocal square root gives the scale.
- DSv4Attention covers HCA, CSA and CSA with auxiliary context in all three
  layouts. The comparison includes detached inputs and teachers, inverse
  RoPE, grouped projection and restoration of sequence-major order.
  Requesting context preserves the CSA output.

The traces assume prepared modules, BF16, positive valid dimensions, valid
prefixes and a single sequence when DSv4 returns context. Main heads
are 64 × 512 and index width is 128. Adjacent prefix differences denote
sequence lengths. Cumulative sums, normalization, views, casts, RoPE, grouped
einsum with flattening and cuDNN operations are trusted. Contiguity and
in-place hints have no value effect in the model. The proofs check calls
to detach, without modeling autograd. Constructor checks, invalid inputs,
storage, kernel arithmetic and differentiation are outside scope.
