<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# RotaryPositionEmbedding metadata

The extractor executes the constructor and forward for both layouts
and for disabled, fixed and dynamic scaling. It records scalar operations,
range construction, outer product, views, stacking or concatenation.
`RotaryMetadata.metadata` checks the resulting frequency buffer and
four-dimensional output against independent dense FP32 layouts. Length
and half-width are symbolic in Lean. Python samples length 32 and width
128, assuming the same operations for positive lengths and even widths.
The [value proof](README.md) establishes the angle formula and channel pairing.

There is no layer-specific fake implementation. `fake_real` proves that
two operator implementations satisfying the metadata contracts agree
on shape, strides, device, dtype and gradient flags. It assumes valid
contiguous views and ordinary FP32 scalar promotion. The registered
inverse frequencies and output do not require gradients. The public
arguments are integers, so this generator has no backward call or saved
autograd tensors. Differentiable applications of the table, manually
trainable frequency buffers and FakeTensor dispatch are outside the proof.

## Public constructor and forward

`RotaryAdmission.lean` covers the positive fractional width parameter.
The extractor reads the constructor's comparison, integer truncation,
frequency range stride and the inferred view dimensions in both layouts.
`width_eq` proves that the effective width is the floor of the dimension
times the percentage capped at one, assuming Python multiplication preserves
this floor. `valid_iff_python` combines positivity of the percentage and
effective width with PyTorch's requirement that a view inferring a dimension
have a nonzero product of known dimensions. An empty sequence fails this
condition for the interleaved layout. The direct layout does not infer a
dimension. Assume valid scalar arguments, positive interpolation denominators,
a positive base and the allocation and arithmetic contracts from the value
and metadata proofs.

`public_layout` links the result to the metadata trace. The last extent is
the effective width plus its remainder modulo two. For example, dimension
six at half width yields four channels, since the width passed to arange is
three. This describes the table generator. Applying the generated table is a
separate operation.

`public_table` combines these results at one admitted configuration.
For every row and output channel it proves that the selected frequency
index is in bounds, its even arange index is below the effective width,
and the angle uses that position and frequency. The same run has agreeing
fake and real layouts and both gradient flags are false.
