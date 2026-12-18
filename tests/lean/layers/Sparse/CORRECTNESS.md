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
in-bounds window starts. The extracted
`DSv4RotaryEmbedding._apply` restores the original frequencies after a
module-wide cast. A fitting lookup on the new device can reuse them.
The table builder supplies stable frequencies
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

## Derivative of the objective

`Point` supplies the child evaluations and the point where derivatives
are taken. `curve` varies the named inputs and parameters jointly along
a real direction. Detached subexpressions keep their values at that
point. This is the stop-gradient interpretation of an autograd graph.
The score ranking is fixed throughout the variation.

Under the local `HasFDerivAt` contracts in `Smooth`, `chain` proves
`HasDerivAt` for the whole graph. Only active children require smoothness.
`derivative` combines this with the adjoint theorem for any list of
outputs, including the three extracted root lists. `parameter_derivative`
identifies the directional derivative with the dot product against the
accumulated gradient of one parameter or input. This is a real arithmetic
result for a scalar objective with fixed output cotangents.

## Python checks at the cuDNN boundary

[check_boundary.py](check_boundary.py) extracts the predicates from
`_validate_tensors`, `compress`, `_Compress.forward`, `select_indices`,
`sparse_attention` and the index builder.
[SparseBoundary.lean](SparseBoundary.lean) proves when the checks pass.
This covers SM100/103/107, CUDA placement, contiguous operands, BF16
activations, FP32 biases and sinks, INT32 offset vectors of equal size
and the projected shapes. The model uses nonnegative dimensions and
compression allocation counts. Device capability belongs to the reference
tensor. The native kernels may have additional restrictions.

The [sparse support notes](../../../../transformer_engine/pytorch/attention/sparse_attention/README.md)
require a complete block in each sequence. This is a caller obligation.
With valid headers, positive lengths and the exact maximum supplied,
`packed_gap` proves that the Python packed helper accepts a batch outside
this requirement exactly when a short sequence and a complete sequence
coexist. `short_sequence` gives lengths `[1,2]`, ratio 2 and prefix
`[0,1,3]`. The extracted helper produces compressed prefix `[0,0,1]` and
capacity 1. `minimal` proves the lower bounds of two sequences, three
tokens and ratio two under these assumptions. This is a difference
between host checks and the documented support domain. The test stops
before calling cuDNN.

## Joint guarantee and comparison with Linear

[SparseBoundary.lean](SparseBoundary.lean) interprets the extracted
attention program as a sequence of checks on its main and optional
indexer paths. `calls_exact` checks the projected widths, overlap flags,
top-k limit, ratio, sequence bounds and attention choice. On dense
prepared tensors with the stated shapes, `public_iff` characterizes the
combined host predicates by `ValidConfig`, device and activation support,
and a nonempty batch. `supported_short` shows why a caller still needs
the per-sequence length condition.

`Sparse.Joint.end_to_end` uses that same request for constructor wiring,
admission, output metadata, values and gradient delivery. Its domain
requires positive lengths with an accurate maximum, a complete window
per sequence, equal lengths in the unpacked case and a ratio of 2, 4
or 128. `compressor` and `indexer` give corresponding statements for
standalone calls, with the caller providing valid views, lengths and
row counts. The graph interprets a projection split as a channel offset
and width. `projection` proves that interpretation satisfies the slice
contract. Then `Realizes` relates the extracted and reference values,
metadata traces and the derivative of the reference objective to the
updates from the extracted graph. Metadata agreement assumes matching
child operators and the real shapes specified above.

`examples` supplies SBHD HCA and packed CSA requests with 128 tokens.
`consistent` exhibits a mathematical child interpretation satisfying the
derivative assumptions for arbitrary input values. This establishes
nonemptiness of the model. The projection used as a witness is not a
model of a cuDNN kernel. As with Linear, child arithmetic remains a
contract. Additional obligations here include valid sequence data,
the cuDNN backend, realization of the graph by PyTorch autograd and
the absence of integer overflow. No numerical error bound follows
from the real derivative. The layers have no local delayed gradient
queue or independently compiled fake implementation.

For auxiliary training, `isolated` uses the separation of parameter
recipients in the extracted graph to prove zero directional derivative
of the main loss in every indexer parameter direction, and conversely
of the auxiliary loss in every main parameter direction. This covers
the detached edges under the same smoothness and adjoint hypotheses.
