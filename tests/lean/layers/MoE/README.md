<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# MoeDispatch and MoeCombine

[extract.py](extract.py) runs the checkout's four basic NCCL EP fuser methods
on a shared buffer. It executes the tensor validators and dequantization
helper. The expert output and its matching backward inputs are arbitrary.
The traces cover inference and training, plain or quantized expert output
and dispatch gradient, and a present or missing received-weight gradient.
Python checks the empty parameter gradients and absent index gradients.

[MoE.lean](MoE.lean) checks token and weight routing, counts, combine output,
and backward delivery against [MoESpec.lean](MoESpec.lean). Missing weight
gradients give zero even with arbitrary conversions. In exact arithmetic
with identity conversions the two backward maps together are the adjoint
of the forward maps for every fixed route, including repeated tokens.

The model follows one hidden channel across a logical global routing map.
Each received slot identifies its source token and flattened top-k weight,
or denotes zero padding. Counts and this map are given. The four EP helpers
are assumed to implement gather or scatter-add and retain the correct route.
Communication conversions are abstract functions on effective values.
This assumes a prepared matching buffer with one call in flight and valid
tensors. It excludes routing construction, physical padding contents, the
intervening expert network, overlap fusions and numerical error bounds.
