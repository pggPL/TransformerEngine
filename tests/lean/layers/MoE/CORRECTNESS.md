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
In contrast, basic dispatch and combine can select different transports.

`window` characterizes the acceptance decision on a recognized five-op
window given its static settings. It includes shared-buffer identity,
matching configs, channel connections and the outcome of the grouped MLP
dimension validator. Assume defined metadata, nonnegative sizes and
accurate observations of the child validators and weight properties.
The proof ends at the eligibility decision. It does not execute the
overlapped GEMMs or establish the accuracy of their arithmetic.
