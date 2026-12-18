<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# MoeDispatch and MoeCombine correctness

[MoECorrectness.lean](MoECorrectness.lean) connects the extracted Python
forward objective to the two fusers' backward results. For a fixed routing
map and exact conversions, `derivative` proves a directional derivative for
simultaneous perturbations of source tokens, routing weights and preweighted
expert output. A missing weight cotangent contributes zero. The routing map
and expert counts are discrete. The [value contract](README.md) specifies
the scatter and gather operations per hidden channel.

[correctness.py](correctness.py) runs the actual basic fusers, state
constructors, allocations and both directions of the graph-mode EP helpers.
It separately executes the real and registered fake implementations of
`prepare_and_dispatch`, `combine`, `combine_bwd` and `dispatch_bwd`. All
four use caller-allocated outputs. Python checks the declarations, native
operand order, handle and count aliases, and empty index and parameter
gradient slots. Lean checks the shapes, dense strides, dtypes, device,
saved route dimensions and output optionality against an independent
signature. It proves equality of the two extracted signatures.

The 64 traces vary real or fake execution, training, INT32 or INT64
indices, quantized combine input, quantized dispatch cotangent and absent
weight cotangent. The latter three choices produce identical signatures,
checked before merging. Assume positive dimensions, contiguous inputs, a
matching buffer used by a single request, static receive capacity and
BF16 EP transport. Native writes preserve output metadata. These profiles do
not run NCCL, FakeTensorMode or Dynamo and exclude host-sized eager EP,
zero copy, MXFP8 transport, overlap fusions and the expert network.

## Routing and admission

For weighted identity experts, `weighted_sum` gives the entire output as
the source token times the sum of its routed weights. `weighted_derivative`
differentiates this dispatch, multiply and combine path through both
fusers for simultaneous perturbations of tokens and weights. `dropped`
gives zero gradient for a weight with no surviving slot. `distributed`
partitions the sum by an arbitrary assignment of received slots to ranks.
This assumes a fixed global routing map, including duplicates, drops and
padding. Native delivery, overflow handling and rank ordering are outside
this proof.

[check_admission.py](check_admission.py) translates both constructors and
the basic input validators, including the combine cotangent. It obtains the
buffer comparison fields from `validate_ep_buffer` and exercises all 4096
mismatch masks. [MoEAdmission.lean](MoEAdmission.lean) proves that the
resulting predicates accept exactly `ValidConfig`. Agreement means the
Python comparisons, including recipe **types**, group identity and global
overflow policy. Assume an initialized EP group, a supplied buffer, and
defined metadata access. This layer of validation does not check every
precondition of the EP helpers or native kernels.

`alignment_gap` identifies a host validation discrepancy in
`EpBuffer.__init__`. Among integers, the guard admits an alignment outside
the stated domain precisely when it is negative. The closest case is
`-1`. The real constructor reaches a stand-in for `tex.ep_handle_mem_size`
with that value. No claim is made about native behavior.
`compact_scales` proves that, for full 32-element blocks and one-byte
scales, EP's scale row alignment holds exactly at multiples of 512 columns.

## Transport

[check_transport.py](check_transport.py) traces independent BF16 or
rowwise MXFP8 E4M3 dispatch and combine-backward choices. It runs the
graph real and fake paths and the direct eager backend path. These
additional 24 traces use widths 512 and 1536. The extracted shape formulas
include the packed data and inverse scales of the grouped results.
[MoETransport.lean](MoETransport.lean) proves the resulting interfaces for
every combination of the two flags. Eager agrees with graph mode given
the same number of receive rows. Eager rows are determined on the host.

These results assume the native receive count, allocations and quantizer
writes obey the traced metadata contracts. The symbolic formulas cover
the branches traced, with no extrapolation of host control flow to other
profiles. They leave quantization error, STE accuracy, global EP execution
and NCCL to the child contracts. The public basic fusers reject zero copy.
There are no independent TP, SP, checkpoint or weight-cache options on
these two fusers.

The transport traces also construct `EpConfig`, `EpBuffer` and both
basic operations and run `validate_ep_buffer`. They check the shared
handle, the expert counts, the saved top-k arguments and the receive
counter location (pinned host for eager, device for graph mode).
Admission includes the config chunk check and the dispatch payload dtype
guard.

## Overlap eligibility

[check_routing.py](check_routing.py) lowers the availability, extra-channel
routing, static rejection and window checks of `moe_overlap.py`.
[MoERouting.lean](MoERouting.lean) proves when the extra channels connect
the dispatch counts to both grouped layers and the routing weights to the
activation. `eligibility` characterizes the static requirements on the
target, tile sizes, chunking, weights and recipes. `uniform_transport`
shows that the overlapped route requires matched BF16 or MXFP8 settings.
Basic dispatch and combine can select different transports.

`window` characterizes the acceptance decision on a recognized five-op
window given its static settings. It includes shared-buffer identity,
matching configs, channel connections and the outcome of the grouped MLP
dimension validator. Assume defined metadata, nonnegative sizes and
accurate observations of the child validators and weight properties.
The proof ends at the eligibility decision. It does not execute the
overlapped GEMMs or establish the accuracy of their arithmetic.

## Composed expert derivative

`network_derivative` handles an arbitrary differentiable expert under a
local pullback contract. It differentiates the whole objective with
respect to source tokens, routing weights and expert parameters at
once, for a fixed routing map and exact conversions. The functions
`network` and `networkGrad` use projections of the same pure extracted
calls. Repeated terms denote the same dispatch and backward state.

`straight_through` proves a separate result when token dispatch and
the combine cotangent use arbitrary conversions. The objective varies
the expert input from its converted base point with an identity tangent
and uses the transported cotangent. It assumes high-precision expert
outputs and received cotangents, and no change from the FP32 cast of
the routing gradient. This is the derivative of the straight-through
surrogate. Quantizer rounding itself need not be differentiable.

## Overlapped execution

[check_overlap.py](check_overlap.py) executes `FusedMoE` forward and
backward, both operand implementations and the grouped weight preparation
and finalization helpers. It starts at a validated five-op window.
[MoEOverlap.lean](MoEOverlap.lean) checks the following results.

- `schedule` and `gradients` check eager preparation, both forward calls
  and both backward collectives. The reverse dispatch runs even if a rank
  returns no token gradient. A second consumer's routing cotangent is
  copied before use. `accumulated` proves that scattering the resulting
  sum accounts for both consumers, assuming a native additive update.
- `storage` checks saved slots, CPU offload selection and backward GEMM
  operands. Frozen weights omit their weight-gradient inputs. BF16 saves
  the FC2 input when needed. MXFP8 requests its recomputation instead.
  The three digits of each `mx` tag are rowwise, columnwise and
  GEMM-swizzled flags. An underscore denotes an absent slot.
- `weight` checks fresh, frozen, main-gradient overwrite and accumulation
  destinations along with marks and returned gradients.
- `scale_location` identifies where the routing weight is supplied.
  `weighting` and `scale_gradient` give value and derivative equivalence
  for applying the weight before or after a bias-free linear FC2 in
  exact arithmetic.

The 6144 traces vary BF16, MXFP8 with BF16 weights, MXFP8 primary
weights, both weight destinations, eager receive sizing, dispatch
gradients, external routing gradients, CPU offload, gate layout, routing
index dtype and the presence of symmetric transport storage. Shapes are
one admissible profile with 67 tokens, 3 experts, 1024 receive rows,
hidden width 512 and FFN width 768. These are control-flow tests, with
shape-preserving native contracts, aligned buffers, high-precision
gradients and no delayed weight gradient. They assume the quantizer,
offload, main-gradient marking and activation recomputation contracts.
No separate Python fake implementation exists for the fused GEMMs.
This proof does not cover the native kernels or physical GPU collectives.

## Symmetric dispatch window

[check_window.py](check_window.py) runs the MXFP8 dispatch-window
allocator, scale sizing code, view cache and EP finalizer, and lowers
the storage capacity check. [MoEWindow.lean](MoEWindow.lean) proves
that rows up to the configured maximum fit in the two slices. For a
positive hidden width divisible by 512, that limit is exact. The proof
covers first allocation, reuse, absence of symmetric memory support,
the cold CUDA graph capture rejection, view-key equality and clearing
the window and view on teardown, including a throwing backend finalizer.
Assume a single bootstrapped group with one device and stream and
successful allocations outside capture. The cache model tracks storage
identity and size. Native writes and stream synchronization are external
contracts.

## Several microbatches

`buffered` proves that one main-gradient overwrite followed by any number
of additions produces the sum of all updates. `untouched` covers the other
destinations. `main_gradient` identifies this buffer with the derivative
of the summed expert loss under the local expert contracts. It assumes
each native GEMM supplies the corresponding expert gradient, with exact
conversions and additions, no delayed work, and a distinct live EP handle
for every outstanding call. Each microbatch can have its own route.

## Joint guarantee and comparison with Linear

[MoETransport.lean](MoETransport.lean) gives a single `end_to_end` theorem
for basic dispatch and combine in the traced training domain. The common
dimensions index the real and fake signatures, the route, effective token
values, expert slots, flattened routing weights and backward results.
The same send and receive switches choose both transport metadata and
the two conversion functions. The result combines acceptance, alignment,
the real, fake and eager interfaces, values, delivered gradients, the
surrogate derivative and the ordinary derivative for exact conversions.
The value model is per hidden channel and uses high-precision expert
outputs and dispatch cotangents. `concrete` and `inhabited` exhibit an
accepted configuration and consistent mathematical child contracts
with a pass-through expert.

The joint training theorem uses the two traced widths, 71 tokens,
384 slots, top-k 2 and three experts per rank, with alignment 128.
The independent admission and algebraic theorems have wider domains.
The identity and scalar-conversion witnesses establish consistency of
the abstractions. They do not prove availability of a native backend.
As for Linear, the native numerical operations remain contracts. The
assumptions specific to these operations include a live non-overwritten
route handle, the same receive count for interface comparison and the
native semantics of rank exchange. No guarantee about accumulated
rounding error or cross-stream execution follows. The overlapped
implementation has its own eligibility, state and accumulation results
above and is outside this basic-operation joint theorem.
