<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Delta attention adjoints and metadata

`correctness.py` traces the same [5,136 local calls](README.md) through
GatedDeltaNetAttention, GatedDeltaNet2Attention, GatedDeltaProductAttention
and KimiDeltaAttention. It records each input's transpose and reshape sequence,
GDP's extra packing, native tensor arguments, checkpoint slots, output views,
contiguous conversion and optional state. The resulting 48 tapes describe all
three layouts with and without checkpointing and final state. The extractor
checks each omitted optional argument against its corresponding empty slot.

These modules use autograd through views and a specialized recurrence.
`backward` folds the adjoints of recorded views in reverse order around a
child pullback. `tape_input` and `tape_output` identify this calculation with
independent index formulas. `python_backward` proves that its pairing with an
input perturbation is the derivative of the [extracted forward](README.md)
paired with output and state cotangents. This includes the GDN2 write tensor,
the GDP expansion of key, value and beta, initial state and optional safe-gate
parameters. An omitted final state sends zero cotangent to the recurrence.

The real-valued theorem assumes a child vector-Jacobian product
(`KernelVJP`) along admissible paths, fixed controls and presence of optional
inputs, and transparent checkpoint replay. Use valid extents and indices,
and choose `Points` to enumerate the relevant input, output and state cells.
The child contract must account for every varying coordinate. This excludes
straight-through gradient rules wherever they differ from the true derivative.

The modules provide no separate fake implementation. `metadata_correct`
propagates symbolic shapes, strides, dtypes, devices and optional slots through
the recorded views and their reverses. It assumes valid layer dtypes, dense
input tensors and output cotangents, and the specified native output, state
and gradient layouts. Reshapes use canonical dense strides, with nondegenerate
axes where a transpose forces a copy. SBHD input gradients are transposed
views before any leaf accumulation. `child_metadata` proves that real and
fake children satisfying the interface yield identical observations exactly
when the direct saved slots agree or checkpointing retains the original
arguments instead. The direct saved slots are opaque. The proof leaves the
native recurrence, native fake support, autograd engine, checkpoint internals,
context parallelism and floating-point rounding outside its scope.

## Public admission and cached offsets

`Delta:Admission` executes the four constructors and public entry checks,
then the adapter validation methods, with symbolic comparisons. Tests of
dimensions split a path into the two possible outcomes. `valid_iff_python`
characterizes the resulting conjunction of checks by a separate
`ValidConfig` for arbitrary natural extents. It includes TP group setup
(early or late), head divisibility, GDP householder count, supported widths,
required gates, flag dependencies, all per-lane dimensions, optional state,
safe-gate parameters and offset metadata. `partition_heads` proves that the
local head counts exactly cover the global count. TP has no internal exchange.

The stages run separately. The model fixes tensor ranks per layout, CUDA
placement on one device, explicit scale, integer head sizes, a pair of KV
widths and no CP group. It uses BF16 Q/K/V and write gates, FP32 decay, state
and beta except BF16 beta for GDN2, and BF16 safe-gate parameters. The shape
check assumes the resolver supplies the corresponding batch size. THD uses
the number of supplied offsets minus one. The offset check varies rank,
length, device and int32 status. GDN also accepts dense offsets of the right
size. The caller must supply valid offset values, including the correct dense
stride. Passing Python checks does not guarantee kernel availability.

`cache_hit` proves reuse exactly for an existing matching device, batch and
sequence length. `cache_correct` and `checkpoint_reuse` establish that the
resolved dense offsets always describe the requested arithmetic progression
and a second identical request allocates nothing, assuming an initially
consistent cache and int32 offsets without overflow.

## Operand types and devices

`Delta:Types` runs the validation methods at valid extents in each layout
with symbolic device IDs, CUDA flags and dtype equality, including set
membership tests. It uses the Linear metadata dtype domain. FP16, BF16 and
FP32 represent the three floating types accepted in some slot, and U8
represents a rejected type. `tokens_iff` and `extras_iff` distinguish the
exact per-variant rules, including GDN2's write tensor and KDA's decay.
`admission` conjoins these checks with the geometry and flag checks above,
binding the entry device to the query device. This factorization assumes
shape checks are independent of dtype and device.

`preserved` proves that every packed operand and corresponding gradient has
the public input's dtype and device, including optional and absent slots.
The same holds for saved arguments when checkpointing. This uses the
actual extracted view tape and the native metadata contract above.

`Delta.Complete.layer` uses one public call and one type assignment for
admission, metadata, native request, forward result and delivered gradient.
The call determines tensor presence, dimensions, layout, gate controls and
Householder count. Numeric control tags encode the fixed Boolean options
and log versus linear domains. The theorem supplies the same checkpoint and
final-state flags to all observations. It uses resolved offsets and explicit
scale and assumes a valid path, in-bounds input and state coordinates, and
the native VJP and replay contracts above. The proof checks output bounds
and input presence. `inhabited` verifies an initial-state example for every
variant and layout, with two heads and width 64. `projection_child` provides
a differentiable example of the child contract on a selected coordinate.
These are local calls without CP. Dense calls in the value traces use
generated offsets. The larger GDN admission set also allows supplied dense
offsets, which must resolve equivalently for the same interpretation.

## Context parallel GDN

`Delta:Context` checks the GDN public CP dispatch, checkpoint argument order
and eager gate. A group selects distributed attention only above size one.
The host descriptor arithmetic is extracted with symbolic ranks. Lean proves
the index and direction of every summary selected from the gathered slots.

The script runs the host and device metadata builders and the distributed
autograd Function with symbolic state values. It traces 224 one-sequence
training scenarios spanning all seven roles, dense or packed cuts, presence
of initial and final states, and missing output and state gradients.
`protocol` checks summary calls, exchanges, seeded or zero prefixes, saving
and the local VJP. `replicate`, `chain_state` and `empty_sequence` prove the
state sums for any finite rank set with the specified unique owners. A
chained state receives one copy of the initial-state gradient. An empty
sequence passes the initial value through and sums replica gradients.

`distributed_adjoint` proves by induction that the reverse summaries on
any ordered list of fragments produce the correct pairing of input
perturbations with gradients. It assumes each local tangent and reverse
summary satisfies the duality identity with the local VJP. Interpreting
the formulas for arbitrary sequences assumes the same routing per sequence,
correct host partitioning, ordered all-gather, sum all-reduce, affine prefix
composition, padding and slicing. The finite Python profiles do not establish
multi-sequence ownership. The proof leaves the
native summaries, distributed runtime and higher-order derivatives outside
its scope. The other three Delta variants have no CP argument.

## CP cache and autograd

`Delta:Cache` executes the CP wrapper with tagged shape and identity fields.
`same_family` and `key_iff` characterize key equality across layouts, device,
CP rank and size, stream and inference mode. Dense offsets derived by the
wrapper use batch and length. Explicit offsets also require object identity,
the tensor version when available, and the first two query dimensions.
`lookup` and `reuse_iff` characterize module and shared-cache hits, misses
and publication. Inference tensors without a version counter always rebuild.
`invalidate_version` rules out a module hit after the counter changes.
The extractor checks retention of the offset tensor, an eight-entry LRU
refresh and eviction, and the order of CP operands. `graph` proves the
local shortcut and gradient-recording decision from all input and state
gradient flags, including missing initial and requested final states.

This assumes valid input metadata, stable identities while held, reliable
version tracking, unique live streams, correct metadata construction and
key-indexed shared lookup. The LRU check uses one concrete insertion history.
Concurrency, tensor mutations bypassing the version counter and native CP
kernel availability are outside the cache proof.

## CP forward and reverse summaries

`Delta:Summary` executes the GDN adapter for both normalization settings
with the FE summary present, missing or rejecting the graph. The fallback
uses ordinary attention with a zero initial state to recover the additive
term, and with an identity state and zero values to recover the transition.
The reverse fallback differentiates an ordinary zero-value call with respect
to its initial state, then transposes the forward transition. The extractor
checks argument roles, scale, normalization, alignment, detachment, optional
states, matrix dimensions and propagation of unrelated errors.

`forward_correct` and `backward_correct` are parametric in the state widths
and in which entries are available. They assume an affine state update
`S T + H`, the same transition for zero-value passes of either width,
and an initial-state pullback of the local output loss independent of the
initial state and values. Native summaries, when used, must implement those
maps. `compose` propagates any initial state across a list of fragments.
`transpose_adjoint` proves the Frobenius pairing identity and `distributed`
instantiates the CP adjoint theorem with the extracted summaries. For each
fragment, the non-state directions supply the state increment and local
loss derivative at the actual incoming state. Their returned gradients
must pair to the local loss derivative plus the state increment paired
with the incoming state cotangent. This remains a contract on the local VJP.

## CP padding and restoration

`Delta:Padding` traces GDN's preprocessor with symbolic positive widths and
the CP wrapper's crop, reshape and transpose with tagged extents. `extension`
proves that Q and K receive the same right padding and that the optional
state receives V and K padding on the correct axes. The resulting width
is the least power of two covering the input and at least 64. `restore`
checks the three output layouts and the optional state slice. `state_adjoint`
proves the pairing of the extracted state extension and restriction for
arbitrary real matrices. Zero-extension invariance of the native recurrence,
storage alignment and the workaround's effect on FE precision remain
assumptions.
