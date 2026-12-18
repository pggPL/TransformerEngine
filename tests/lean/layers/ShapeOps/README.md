<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Shape and extra tensor operations

[extract.py](extract.py) loads the checkout's `Identity`, `Reshape`,
`AddExtraInput` and `MakeExtraOutput` classes with the eager
`BasicOperation` fuser methods. It runs their constructors, forward and
optional backward on symbolic buffers. It varies in-place operation and
whether the caller consumes the extra output. The tracer models detached
views with shared storage and records the post-call buffers and aliases.

[ShapeOps.lean](ShapeOps.lean) proves that the extracted steps produce the
specified outputs, saved shape, gradients and in-place updates. It also
proves that the returned gradients paired with arbitrary input directions
give the directional derivative of the extracted forward loss. The loss
pairs each consumed output with its incoming gradient.

The native contracts assume exact real addition of equal shapes and reshape
preserving flattened order and element count. Lean quantifies over resolved
shapes. The trusted Python trace represents source and target by distinct
tuples of two and three symbolic axes. It assumes disjoint initial buffers,
a present main gradient when backward runs and no other consumers of mutated
buffers. Dimension inference, broadcasting, strides, floating-point error,
autograd version counters and multi-operation fusion are outside the model.
