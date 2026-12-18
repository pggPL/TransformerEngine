<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Sparse forward, backward and metadata

[SparseCorrectnessSpec.lean](SparseCorrectnessSpec.lean) interprets the
[extracted forward programs](README.md) as graphs with input and parameter
leaves. Each split contributes to the same projection parameters.
[correctness.py](correctness.py) runs the checkout's custom autograd
functions for cuDNN compression, sparse attention and Triton RoPE. The
trace includes the actual saved operands, native backward calls, returned
gradient positions and absent gradients. It checks both overlap modes and
the copied and marked-in-place rotary paths.

[SparseCorrectness.lean](SparseCorrectness.lean) proves the following
properties.

- `native_backward` compares the extracted calls and gradient routing with
  the required native interfaces. `adjoint` composes their local adjoints
  with the other child operations. `sparse_gradients` checks all three
  layers, including auxiliary outputs. `gradient_at` sums contributions to
  each named input or parameter and checks the pairing against a direction
  supported on that leaf.
- `index_discrete` shows that selection alone produces no updates.
  `separated` and `recipients` show why the auxiliary context can only
  update the indexer and why the main path cannot train it.
- The three `*_slots` theorems check public training outputs, strides,
  dtype, device and detach flags. Compressor weights preserve the fused
  projection strides and offset. For SBHD with a singleton dimension,
  the transposed strides survive the contiguous call. The model uses valid views
  and models the final contiguous copies.
- These layers have no separate Python fake implementation. `metadata`
  proves that substituting compatible child metadata rules preserves every
  output, saved slot and backward signature on the graph. The native
  operand names and backward slot permutations come from the same
  extracted autograd traces as the adjoint proof. This does not establish
  backend support for FakeTensorMode or compilation.

The derivative model fixes a realized execution, uses local linearizations
on finite real vectors padded to a common dimension and assumes adjoint
child pullbacks. PyTorch is assumed to deliver and add edge cotangents.
Detached tensors and discrete choices are held constant. Positions, RoPE
tables and sequence metadata are fixed. The native shape and arithmetic
contracts, the translation to graph operations and layout-valid inputs
remain trusted. The proof covers first-order routing, excluding rounding,
autograd execution order, cache updates and higher-order gradients.

## Admission and construction

[check_admission.py](check_admission.py) lowers the rejection conditions
from the DSv4 constructor, RoPE width guard, forward and packed prefix
builder. [SparseAdmission.lean](SparseAdmission.lean) proves that passing
these checks is equivalent to `ValidConfig`. Dimensions are natural
numbers, with `seq` the supplied maximum in packed mode. A packed offsets
vector has length `batch + 1`. Its values, bounds and monotonicity remain
caller obligations. The public host checks alone do not ensure cuDNN
support or that the child layers accept every configuration.

[check_construction.py](check_construction.py) runs the three constructors
and the default rotary constructor on accepted branches. It checks option
forwarding using distinct tags for device, parameter dtype, epsilon and
frequency base. [SparseConstruction.lean](SparseConstruction.lean) proves
the fused widths, normalization sizes, indexer selection, sink and APE
geometry, and the exact reconstruction of channels by output groups. It
distinguishes default lazy, prebuilt and custom rotary modules. This
covers constructor wiring under successful child allocation, without
checking arbitrary custom rotary code or available device types.

## Default rotary cache

[check_cache.py](check_cache.py) traces the actual cache miss, growth,
device move and hit paths. [SparseCache.lean](SparseCache.lean) proves
that every transition preserves frequencies, that the next shorter lookup
on the same device reuses the table, and that compressed lookups use
in-bounds window starts. The table builder supplies stable frequencies
for the same positions, and device moves preserve values. The proof
assumes a fixed ratio, width and frequency base across calls.

Compared with Linear, these layers expose no independent TP, SP, weight
cache or activation checkpoint settings. DSv4 rejects global FP8. The
child contracts cover the actual projection and norm implementations.
The cache above is specific to the default RoPE module.

## Packed causal indices

[check_indices.py](check_indices.py) symbolically executes
`_prepare_sparse_kv_indices` on an arbitrary query row, for both HCA and
CSA. [SparseIndices.lean](SparseIndices.lean) proves the exact local window
and its padding, the eligibility of each CSA candidate, and completeness
of HCA when capacity covers the sequence's compressed length. A compressed
entry is live exactly when it belongs to this sequence and its entire
block has finished. The returned live index includes the offset of all
uncompressed entries. The invalid sentinel is `-1`.

Assume valid prefixes, correct row assignment by repeat-interleave,
standard broadcasting and arange semantics, and indices that fit INT32.
The proof treats the CSA top-k values as arbitrary candidates. The child
kernel's score ranking is a separate contract.
