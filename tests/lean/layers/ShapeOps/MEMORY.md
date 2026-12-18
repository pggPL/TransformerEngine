<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Shape operation storage

[ShapeOpsMemory.lean](ShapeOpsMemory.lean) checks both absolute peaks,
retained bytes and safe releases. [memory.py](memory.py) runs the eager
fuser methods and records new storage in reshape, addition and in-place
addition. It tracks storage identity through detached views and uses the
returned tensors to decide which allocations survive the call.
The `training_bound` theorem bounds a combined run when the actual steps
fit the schedule under [covers](../../LayerMemory.lean).

Let B = elements × element bytes. The table gives **additional** bytes at
peak. C, A and I are simultaneous scratch for copying reshape, fresh addition
and in-place addition. Exclude scratch from each entry for retained bytes.

| Operation | Forward | Backward with gradients |
| --- | --- | --- |
| Identity | 0 | 0 |
| Reshape | B + C for a copy, else 0 | B + C for a copy, else 0 |
| AddExtraInput | I in place, else B + A | 0 |
| MakeExtraOutput | 0 | 0 without an extra gradient, otherwise I in place or B + A |

Forward starts with ambient bytes and B for the input, plus B for the
distinct extra input of AddExtraInput. Inputs and outputs stay live.
Backward starts at the end of forward plus B for the main gradient and,
for a consumed MakeExtraOutput, another B. With gradients disabled there
is no backward work or incoming storage. Repeated outputs, repeated
gradients and views share storage.

The contracts assume equal-sized dense tensors with disjoint initial
storage, independent view/copy decisions in each direction, storage-free
views, and no hidden allocations outside the indicated scratch. The
trace uses distinct symbolic two- and three-axis shapes. Context shapes
and Python objects are host metadata. Allocator reservations, autograd
bookkeeping and subsequent fuser operations are outside the accounting.
