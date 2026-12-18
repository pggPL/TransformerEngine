<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Forward and backward peak storage

Run one or more named suites from the repository root, or omit the names
to check all 22. Memory checks need Python and the pinned Lean toolchain.
They run on CPU without Mathlib or a CUDA installation. Use an isolated
environment because the extractors execute source from the checkout.

```bash
bash qa/L0_lean/test.sh --memory Linear
bash qa/L0_lean/test.sh --memory DPA MHA Transformer
bash qa/L0_lean/test.sh --memory
```

## What counts toward a peak

[LayerMemory.lean](../LayerMemory.lean) measures live device storage on one
rank in bytes. Start with the resident parameters, inputs, existing buffers
and other live storage specified by the layer. Count each allocation once.
A view, a saved reference or a gradient written into an existing buffer
can keep its backing storage alive without allocating another copy.

Each `Step` gives three byte counts. `alloc` enters the live set, `temp`
is simultaneous scratch used only within this step, and `free` leaves the
live set at the end. Split a call into more steps if these lifetimes differ.
For a step starting with `L` bytes the peak is `L + alloc + temp` and the
next step starts with `L + alloc - free`. The empty schedule peaks at `L`.

For example, a layer starting with 100 bytes may allocate 40 output bytes
and use 12 scratch bytes, then allocate 20 more and release 40. Its forward
peak is 160 bytes and 120 bytes remain. Adding a fresh 20-byte incoming
gradient makes the backward entry 140 bytes. Reusing an existing gradient
buffer would add zero.

## Exact peaks and upper bounds

An equality such as [ShapeOpsMemory.peaks](ShapeOps/ShapeOpsMemory.lean)
gives the exact peak **of the stated schedule** at the supplied sizes.
For example, the [MHA schedule](MHA/MEMORY.md) assumes serial reverse
autograd execution with the query projection before the KV projection.
It takes DPA's saved bytes and temporary workspace as child costs. If a
child cost is a budget, the resulting number can exceed actual usage.
Changing the order or overlapping those branches requires a new schedule
or a proof that the old budget still covers each step.

An inequality such as [ShapeOpsMemory.training_bound](ShapeOps/ShapeOpsMemory.lean)
gives an upper bound for other executions under explicit conditions.
The common lemmas below apply to any schedule in this model.

- `peak_append`, `endLive_append` and `valid_append` compose schedules.
  The second schedule starts from the first one's final live storage.
  `training_peak` includes the arrival of fresh output gradients between the
  two passes. The combined peak is the maximum of their absolute peaks.
- `valid` proves that subtraction never underflows. Storage identity is a
  separate assumption. `storage_step` shows why the arithmetic is sound
  when the old, fresh and temporary storage IDs are unique and the released
  and retained IDs partition the old and fresh allocations. The layer
  models rely on the documented alias and lifetime contracts to establish
  that partition in the runtime.
- `peak_bound` and `training_peak_bound` permit conservative child budgets.
  At each aligned step
  both the extra bytes at peak and the net increase in live bytes must
  fit the budget. This also covers a child that uses less scratch than
  its contract allows.

The resulting formulas are conditional on the Python extraction, selected
profiles and child contracts. They describe tensor storage and explicitly
modeled workspaces. They omit allocator rounding, caching, fragmentation,
host memory and any runtime overhead outside the contracts. Concurrent
work must be included in the live or temporary storage of overlapping steps.
The checks alone cannot predict whether a device will run out of memory.

## Layer index

Each link describes the formulas, source paths and assumptions for one
suite. The [value index](README.md) lists the API names in the same groups.

| Area | Memory contracts |
| --- | --- |
| Linear projections | [Linear](Linear/MEMORY.md), [Grouped](Grouped/MEMORY.md), [LinearOps](LinearOps/MEMORY.md), [GroupedOps](GroupedOps/MEMORY.md) |
| Normalization | [Norms](Norms/MEMORY.md), [NormLinear](NormLinear/MEMORY.md), [NormMLP](NormMLP/MEMORY.md) |
| Attention | [DPA](DPA/MEMORY.md), [MHA](MHA/MEMORY.md), [MLA](MLA/MEMORY.md), [Rotary](Rotary/MEMORY.md), [Delta](Delta/MEMORY.md), [Sparse](Sparse/MEMORY.md) |
| Composition | [Transformer](Transformer/MEMORY.md), [Sequential](Sequential/MEMORY.md) |
| Elementwise operations | [Activations](Activations/MEMORY.md), [Elementwise](Elementwise/MEMORY.md), [Conversions](Conversions/MEMORY.md) |
| Layout and communication | [ShapeOps](ShapeOps/MEMORY.md), [Padding](Padding/MEMORY.md), [CollectiveOps](CollectiveOps/MEMORY.md), [MoE](MoE/MEMORY.md) |

When changing a layer, update its `memory.py` extraction or source checks,
then inspect the independent formula in `<Name>Memory.lean`. Track new
allocations, their last use, any aliases, and whether saved state survives
until backward or must be recomputed. Verify both passes and try a changed
allocation or release in a scratch copy. Keep generated Lean modules in
the temporary build directory.
