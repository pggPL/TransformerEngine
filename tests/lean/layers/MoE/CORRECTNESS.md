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
BF16 EP transport. Native writes preserve output metadata. The tests do
not run NCCL, FakeTensorMode or Dynamo and exclude host-sized eager EP,
zero copy, MXFP8 transport, overlap fusions and the expert network.
