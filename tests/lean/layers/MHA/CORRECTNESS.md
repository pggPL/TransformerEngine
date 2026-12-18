<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# MultiheadAttention backward and metadata

[Packed cross attention](ATTENTION.md) joins the three public projections
with the DPA child on one FP16 profile. It also checks the derivative
along simultaneous input and parameter curves.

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

## Projection construction and overlap

[check_children.py](check_children.py) supplies MHA with the
checkout's Linear and LayerNormLinear constructors. Allocation, base
parameter registration, distributed world size, UB readiness, parameter
reset and FP8 metadata initialization use abstract contracts. The
extractor checks parameter and split sizes and feeds projections of the
constructed widths into the checkout's MHA reshapes. These are width
checks on nonempty rows. They skip native GEMM and DPA execution.

[MHAChildren.lean](MHAChildren.lean) checks self and cross attention with
12 heads, six or 12 GQA groups, width eight, hidden size 128, TP size
one, two or three and both interleaving flags. `partitions` distinguishes
constructor rejection, incompatible local views and compatible views.
The profiles include RMSNorm or a bad norm name, CUDA or meta and plain
or FP8 primary parameters. Quantized primary parameters require fused
QKV parameters here. The regular Linear constructor forbids parameter
splitting on meta. Self attention with pre-normalization puts the split
in LayerNormLinear and avoids that particular guard.

After construction, `view_iff` gives a mismatch exactly when TP size
exceeds one and `set_parallel_mode` is false. For example, with two ranks,
12 query heads and six KV groups, a self projection emits 192 channels
but the local view has 96. This assumes no external repartitioning
between construction and forward.

A second family checks both attention kinds, both projection types,
one or two ranks, all combinations of SP and parallel mode, the five
overlap controls and the Userbuffers or cuBLASMp backend. `transport`
checks when UB initialization is required, the row and column overlap
flags, bulk suppression by explicit dgrad reduce-scatter, and the
cuBLASMp fallback. The `active` bit means multi-rank SP with parallel
mode set. Actual transport and backend compatibility are delegated to
the children.

[LayerNormLinear in MHA](../NormLinear/ATTENTION.md) checks two additional
pre-normalized training profiles. It carries the FSDP2 dgrad failure and
the unsharded cached or saved weight dtype discrepancy through the
extracted projection and the outer MHA metadata. Run these checks with
`--correctness NormLinear:Attention`.

## Joint TP training profile

[check_training.py](check_training.py) checks one common family of self
and cross attention calls from construction through backward. It runs the
MHA, Linear and LayerNormLinear constructors and checks the partition,
parameters and routing against the state passed to both public projection
forwards. For the compiled flag it intercepts each dispatched custom op
at its argument boundary and runs the checkout's fake functions on specs.
Eager execution uses the projection autograd functions, including context
restoration. The argument records must agree after removing an inactive
weight gradient store, which the compiled path omits. The compiler,
dispatcher and device kernels are outside this check.

[MHATraining.lean](MHATraining.lean) proves `TPTraining.training_iff`.
The profile specializes MHA admission and adds the child's normalization
guard. The extractor runs all 1,024 choices of SP, attention kind,
pre-normalization, extra norm output, TP size two or three, six or 12 GQA
groups, weight interleaving, layer number zero or one, first mask dtype
and valid or invalid norm name. It checks every successful call against
the corresponding valid-guard trace. The joint theorem relates admission
to the observed success, public shapes, reference graph, parameter
gradients, ordinary accumulation, distributed adjoint and metadata.
For each projection it compares both traces to an independent description
of outputs, saved and restored slots and gradients. This includes aliases,
dense layout, device, BF16 payloads and local FP32 normalization statistics.
Inactive parameter slots preserve prior gradients. The write rule assumes
PyTorch adds each returned gradient once or initializes an empty slot.

The graph uses THD with 10 query and 14 encoder rows per sequence shard,
hidden size 128, 12 heads of width eight, fused QKV parameters, optional
LayerNorm, a boolean second mask, and trainable BF16 parameters without
projection bias. It excludes FP8, cache, FSDP, overlap, RoPE, Q/K norm,
checkpointing, delayed or fused weight gradients. The distributed theorem
uses the local tangent and adjoint contracts above. The metadata join
requires DPA to accept the actual Q/K/V views or copies with their
strides and supply the specified dense context and upstream gradients.
No MHA-specific fake is registered. The compiler flag applies to the
projections. Missing THD maximum lengths cause `_needs_eager_dpa` to
select eager DPA. This family cannot discharge the
different precision, cache and sharding premises of `NormLinear:Attention`.

## Distributed error bounds

[MHARounding.lean](MHARounding.lean) bounds one output coordinate of the
extracted TP graph for any rank count with a chosen destination rank.
Each local projection supplies a target contribution and an absolute
error bound, including any inherited errors from earlier sublayers.
An independent bound covers all-reduce or reduce-scatter. The latter
sums contributions after taking the destination slice. `projected`
bounds the output, the encoder gradient in cross attention, the input
gradient without pre-normalization and the cotangent at the normalized
activation with pre-normalization. Returning that activation adds a
separate bound for the extra cotangent addition. The result stops before
the norm VJP in that case. It does not derive hardware constants or
presume a fused main-gradient buffer.
