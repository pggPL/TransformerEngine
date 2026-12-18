<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# MultiheadAttention backward and metadata

`backward_adjoint` pairs an arbitrary output cotangent with the JVP of
the Python graph in [extract.py](extract.py). The result equals the pairing
of [backward](MHACorrectness.lean) with the input and parameter directions.
Use one tagged tensor type for all spaces and a common additive target for
pairing, e.g. real inner products. Interpret modules at a fixed forward
pass as local differentials, with arbitrary fixed parameter directions.
The `Contracts` premise in this instantiation includes the linearizations
of fused and split projections. `Adjoints` imposes local pairing identities
on their individual Q/K/V components and the other children. For added
bias the bias child includes the adjoint of broadcasting. Separate bias
receives its own cotangent.

The proof reverses both orders of RoPE and Q/K normalization. It routes
K and V gradients to the encoder in cross attention and adds them to the
query input gradient in self attention. A returned normalization result
contributes before the pre-norm pullback. Disabled paths contribute zero.
Parameter components include the projection weights and any internal
biases, normalization parameters, DPA parameters and output bias. Position
tables are fixed. Replay must reproduce the same local differentials.

MHA has no separate backward or fake function. We prove a pullback of its
extracted graph assuming PyTorch's chain rule for ordinary tensor operators.
[correctness.py](correctness.py) re-executes MHA with the compiler switch
on across the [forward profiles](README.md). Packed DPA then uses `select`.
For the dense packed profiles it compares the shape, strides and offset
of the resulting views with the eager split and squeeze. It runs the
checkout's `SplitAlongDim.forward` and `.backward` with independent dense
gradient buffers and with adjacent views of one dense allocation. The
resulting section permutations enter `packGrad`. For `select` we assume
the usual scatter into disjoint slices, logically equivalent to concatenation.
Layout checks are finite. Arbitrary strided or overlapping buffers are excluded.

`fake_matches_real` compares the two extracted graphs on metadata. Each
child propagates a slot and its saved slots, including shapes, strides,
dtypes, device and absence. Both forward implementations must satisfy a
common local specification. Each backward child must agree on metadata for
equal inputs and its saved local state. The proof covers DPA operands,
output tuple, hidden and encoder gradients and all parameter slots even if
the two backward routes differ on storage reuse. Child metadata, autograd
execution, native kernels, graph admission and numerical accuracy remain
outside the proof.

## Tensor and sequence parallelism

[correctness_parallel.py](correctness_parallel.py) runs the MHA constructor
and forward, the partitioning fragments of both projection constructors
and the public eager `Linear` and `LayerNormLinear` forward and backward
paths. It supplies symbolic GEMMs, normalization, DPA and collectives.
The incoming DPA gradient comes from the actual output projection backward.
The DPA pullback returns packed projection gradients in the same lane order
as the forward. Python checks channel indices, head counts and local weight
gradient shapes.

[MHAParallel.lean](MHAParallel.lean) checks three properties.

* `shapes` recovers the rows and width of output, optional normalization,
  hidden and encoder gradients and the cotangent at the normalization
  kernel. The input projections and the DPA output cotangent see full
  sequences. The exposed tensors have local rows with SP.
* `routes` checks the whole communication order. With SP, column-parallel
  input projections gather before GEMM and reduce-scatter their input
  gradients. The row-parallel output does the reverse. Without SP, partial
  output and hidden or encoder gradients use all-reduce. The local gradient
  of the returned normalization is added **after** the collective and
  before the normalization pullback.
* `input_adjoint` pairs those gradients with arbitrary input and encoder
  directions at fixed parameters. Its hypotheses describe the local
  differential and pullback of each child, a symmetric additive pairing,
  and per-rank gather, scatter and reduction laws. The proof exchanges the
  rank sums to match gather with reduce-scatter. With SP it sums over
  shards. Without SP it counts a replicated output once, requiring replicated
  input directions and main output cotangents. The optional normalization
  cotangent contributes at the selected rank.

The 128 traces use two or three ranks, 12 heads of width eight, 6 or 12
KV groups, both fused projection orders, self and cross attention, TP with
and without SP, and both pre-norm and return-norm flags. They use BF16 THD
inputs of width 128 with 10 query and 14 encoder tokens per shard. The
Lean formulas generalize the row arithmetic to divisible token counts and
the pairing to any inhabited finite rank group. The extraction trusts
the fixed shape profiles for Python branching. It omits projection bias,
Q/K normalization, RoPE, FP8, overlap, checkpointing and compiler dispatch
in these distributed traces. Parameter adjoints are covered separately by
the single-rank proof above.
