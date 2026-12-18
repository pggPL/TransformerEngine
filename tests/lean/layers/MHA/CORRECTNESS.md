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
gradient shapes. Each weight-gradient GEMM must consume the activation
expression used by its forward GEMM, including any repeated gather.

[MHAParallel.lean](MHAParallel.lean) checks the following properties.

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
* `parameter_routes` and `training_adjoint` add arbitrary simultaneous
  directions for row, first and optional KV weights and for normalization
  gamma and beta. Each `Pull` closes over a fixed forward activation.
  `Trainable` specifies the local JVP with those parameter directions and
  its dual pairing. Sharded weights contribute at every rank. Normalization
  contributes at one rank for replicated TP and at all ranks for SP, with
  shared directions for shared parameters. This accounts for parameter
  contributions before an external optimizer or data-parallel reduction.

The 128 traces use two or three ranks, 12 heads of width eight, 6 or 12
KV groups, both fused projection orders, self and cross attention, TP with
and without SP, and both pre-norm and return-norm flags. They use BF16 THD
inputs of width 128 with 10 query and 14 encoder tokens per shard. The
Lean formulas generalize the row arithmetic to divisible token counts and
the pairing to any inhabited finite rank group. The extraction trusts
the fixed shape profiles for Python branching. It omits projection bias,
Q/K normalization, RoPE, FP8, overlap, checkpointing and compiler dispatch
in these distributed traces. The distributed DPA child has no trainable
parameters in this profile.

## Public checks

[check_admission.py](check_admission.py) runs the constructor with symbolic
head, GQA and rank divisibility tests, the checkout's `divide` and the
actual lists of attention kinds and bias modes. The effective rank count
uses the group when present. Omitting the GQA count defaults to the head
count. Omitting the layer number defaults to one. The explicit layer
number may be any integer. `shared_norm_iff` distinguishes the shared
parameter-free L2 module from separate RMSNorm and LayerNorm modules.

[MHAAdmission.lean](MHAAdmission.lean) proves `admission_iff` for these
checks and the checks before the first projection. Scope assumes positive
effective ranks, heads and group count, specified positive head width,
valid child constructors and a default window. The constructor tracer
records divisibility and positivity predicates on the passing path.
The forward profiles try default and overridden masks, seven standard
mask names and an invalid name, a policy sentinel, and absent or two
independently typed masks. The two Booleans record equality with the
Boolean dtype. The Q/K norm profiles cover no norm, the three supported
names and an invalid name. Unrecognized names are represented by the
invalid case. The checks do not imply that projections, cache, backend,
dtype or head layouts are supported by the children.

## FP8 boundaries, cache and replay

[check_boundaries.py](check_boundaries.py) follows the checkout's
forward and `_update_output_quantizer_roles`. It starts the four edges
with stale role markers, checks every consumer and name, and records the
state at capability negotiation and at the projections. The recipe
profiles vary enablement, attention and whole-MHA flags, scaling class,
custom recipe, RoPE and an explicit recipe override. The current/MX
flags represent effective capabilities. When negotiating, the initial
recipe reports different flags from the DPA child so bypassing that
child is observable. Overrides select delayed, current or MX scaling.

[MHABoundaries.lean](MHABoundaries.lean) proves the independent policy
for QKV output, DPA output, projection dgrad and all four roles. Enabled
whole-MHA custom recipes preconfigure roles before negotiation.
`roles_iff` characterizes when these roles coincide with the payload
choices. Under current or MX scaling an edge may have a role despite a
non-FP8 payload. RoPE always excludes an FP8 QKV projection output.

A second family runs without FP8 and varies inference, cache presence,
checkpoint, padded lengths, RoPE, Q/K RMSNorm and CPU offload. `cache`
checks allocation only on an inference miss, sequence offsets and padded
lengths for both rotations, packed eligibility and replay request.
Both families exercise self and cross attention with four heads/groups,
width eight, THD format, optional centered pre-RMSNorm, both accumulation
flags and all three first-microbatch values. Python checks forwarding
those controls and the cache object. Child backend selection, role
implementation, KV tensor updates inside DPA, RNG restoration during
actual replay and weight workspace invalidation inside Linear remain
child contracts. The families are separate and do not claim that every
combination of flags can reach a native backend.
