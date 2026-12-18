<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# DotProductAttention

[extract.py](extract.py) executes the final preference logic of
`get_attention_backend` after capability filtering. It runs the checkout's
`DotProductAttention.forward`, `check_set_window_size` and checkpoint wrapper
on abstract inputs with an empty backend cache and each possible selected
backend. A Python check also exercises the unavailable-backend exception.

[DPA.lean](DPA.lean) proves that the choice follows the priority order,
including the THD training dropout exception on SM100/103 with FA2 available.
It proves that the selection is available and that rejection occurs exactly
when no backend is eligible. `call_correct` checks Q/K/V order, mask and
window normalization, cumulative length sources, CP length scaling and
checkpoint routing. Flash omits the diagonal keyword and bypasses the
checkpoint wrapper. `forward_correct` composes these properties with explicit
backend validity and checkpoint transparency assumptions. The result type
and reference attention function are arbitrary.

The traces cover BF16 separate Q/K/V with 8 query heads, 4 KV groups and
head dimension 64. They vary self/cross attention, SBHD, BSHD and THD
(explicit maxima and offsets), all seven scalar masks on dense inputs,
padding masks on THD, default or left alignment, full or (19, 3) windows,
one rank or two-rank P2P, checkpointing, training and dropout (0 or 0.1).
The preference profiles use SM89, SM90, SM100 and SM103. The model
distinguishes backend families and assumes compatible installed versions.

[thd.py](thd.py) separately traces the padded mixed-THD helper with two
policies and the actual `_IdentityWithMaskedGradient` methods. Given disjoint
query masks, `padded_lanes` proves that each output lane takes its owning
policy's result or zero. Each policy's Q gradients use the query mask and
its K and V gradients use the KV mask. Token selection and per-policy
attention results and gradients are inputs to this check.

The Python extraction, supplied module state, layout detection and length
primitives are trusted. Support must exclude invalid pairs of backend and
request, including CP on Unfused. Numerical attention, backend gradients,
RNG, version guards, cache reuse, grouped THD dispatch, packed QKV, head padding,
bias, FP8, inference and export are outside these theorems.
