<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# MultiheadAttention storage

`MHAStorage.forward_storage` and `backward_storage` prove valid releases,
peak bytes and bytes remaining for the packed self- and cross-attention
profiles. The trace observes the real forward order on the value extractor's
tagged views, tests that DPA receives the packed buffer, and checks optional
norm and bias returns. It varies both return switches, input LayerNorm,
checkpointing, format and parameter layout for six heads and six KV groups.
The model excludes Q/K normalization, rotary transforms, KV cache, FP8,
CPU offload and distributed execution.

`Shape` converts rows and widths to unique storage bytes. The external
baseline includes inputs, weights and biases plus other live allocations.
Query and output widths before the final projection equal heads times head
dimension. Key and value rows come from the encoder for cross-attention.
The input LayerNorm keeps a normalized tensor and two FP32 statistics per
row. Returning this tensor extends its lifetime. A separate bias aliases a
resident parameter. Packed views, including the individual heads, cost zero.

The forward peak above baseline is the greater of the KV projection peak
(cross only) and the packed projections plus norm storage plus the largest
of query workspace, DPA output with saves and workspace, and DPA output
with saves and the final projection result and workspace. `dpaSaved` counts
additional retained storage only. The caller supplies checkpoint-specific
DPA saves and workspace, including any replay in backward.

Backward starts with forward storage and fresh gradients for all returned
values. The output projection produces a context gradient. DPA produces
packed gradients while the context, its gradient, DPA saves and projected
inputs are still live. The projections then consume their packed gradients.
The peak compares those stages in `backwardExtra`, above the persistent
baseline. `backward_overhead` subtracts the saves already live at entry
to obtain the increase over the actual backward start. Returned forward values,
incoming gradients and fresh parameter and input gradients stay live.
An incoming separate bias gradient doubles as its parameter gradient.

These formulas assume reverse serial autograd order (query before KV),
no additional saves, fresh dense gradients, common element width and no
gradient accumulation. Child workspaces include private intermediates,
layout conversions and any parameter concatenation, and are charged while
that child's inputs and outputs coexist. Different autograd schedules,
input aliases, allocator reservation and native workspace sizes are outside
the proof.
