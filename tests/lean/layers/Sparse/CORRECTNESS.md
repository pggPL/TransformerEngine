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
