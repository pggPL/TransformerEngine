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
