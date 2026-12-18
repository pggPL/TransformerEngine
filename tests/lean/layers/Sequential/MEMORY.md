<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Sequential storage

[SequentialMemory.lean](SequentialMemory.lean) uses the source-derived
grouping and forward traversal for arbitrary module lists. Each ordinary
module or fused group supplies a `Cost` in bytes. Use the cost of the
actual fusion, including any internal channels. The model treats repeated
occurrences of the same group as having the same cost.

[memory.py](memory.py) executes a forward loop iteration with distinct
storage tokens. After a fuser, `xs` holds the same primary as `x`. An
ordinary module rebinds `x` while `xs` keeps the previous fused primary.
That storage survives intervening ordinary modules until the next fuser
rebinds `xs`, or until return. The four extracted transitions check both
single and tuple returns.

- `forwardExtra` takes the maximum of the live intermediates before the
  call, the retained prefix plus inputs still live at launch, fresh outputs
  and child scratch, and the remaining groups' peak. Forward returns the
  final primary, all side outputs and all saved storage.
- Backward starts with that exit plus the incoming primary and side
  gradients. `reversePeak` visits groups in reverse. Each child overlaps
  its saved data, incoming transient, new input gradient, persistent
  parameter and side gradients, and scratch. It releases its saves and
  consumed transient after the call. `backwardExtra` subtracts the initial
  saved bytes to express the peak above backward entry.
- `forward_memory` and `backward_memory` prove valid releases, exact peaks
  and final live bytes for these schedules. For inference use the forward
  theorem with zero saved bytes. [LayerMemory.covers](../../LayerMemory.lean)
  permits upper bounds when scratch and outputs peak at different times.

Entry includes caller inputs, parameters and unrelated resident storage.
Count only distinct new child bytes. Charge a view of pinned storage zero,
and assign an output also saved for backward to its longest-lived class
once. Output and caller gradient storage stay pinned through backward.
The model assumes serial group calls, immediate release at last use,
one reverse pass through the full chain and child scratch simultaneous
with new results. It excludes transient aliases across group boundaries,
allocator overhead, overlapping backward branches, autograd hooks and
preallocated buffers passed via custom kwargs.
