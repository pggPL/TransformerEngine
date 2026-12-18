<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# TransformerLayer and DropPath correctness

## Reverse mode

`Reverse.transformer_backward` runs the [extracted Python graph](README.md)
over tapes. For any direction and output cotangent, differentiating their
scalar objective at zero gives the pairing of the pulled-back gradients
with that direction. This covers every successful extracted layout, both
training flags and all fusion and export flags. Rejected layouts have no
output to differentiate. `Reverse.dropPath_backward` also applies separately
to DropPath.

Each tape holds the primal curve, its tangent and a pullback into the
original inputs and parameters. `Reverse.Role` distinguishes the hidden
input, encoder input, each stage's norm, projection parameters and output
bias, and the final norm. Flatten each group into a common sufficiently
wide real vector, with unused coordinates zero. `broadcast` sums cotangents
with the same bias index. `fanIn` adds contributions to every shared role,
including branches using a normalized residual, shared hidden input in
parallel attention and MLP, and the encoder supplied to cross-attention.

The proof assumes the child tuple conventions in `Contracts` on tapes,
differentiable child kernels with local JVP and adjoint laws in
`Reverse.Contract`, and ordinary reverse-mode autograd semantics. Each
child receives one group of parameters and an optional encoder argument.
Projection output bias is handled explicitly. The index map, masks and
random draws are fixed along the direction. Dropout includes keep scaling.
Multiplication and division here have a constant right operand. The
theorem concerns ideal real arithmetic with positive keep probability.
It does not verify CUDA numerics, RNG generation, gradient storage,
autograd scheduling or the implementation of a child's backward.

## Metadata

Neither class has its own custom fake implementation. `Shapes.transformer_metadata`
runs the extracted program on two possibly different backends and proves
equality of observed result, optional saves and optional gradient metadata,
including shape, strides, dtype, device and alias labels. `Shapes.Local`
requires equal observations on inputs to propagate through each primitive
and child, including the child's bias and normalized return slots. Thus
the theorem checks composition under local real/fake agreements. It
does not establish these agreements in PyTorch or enumerate the saves
internal to a child.

`correctness.py` additionally runs the checkout's DropPath forward with
symbolic 3-D extents on a dense FP32 CUDA profile. `mask_and_alias` checks
the random draw shape, shift, in-place floor, scaling and multiplication,
and checks identity aliasing when disabled or evaluating. As in the
value extraction, the two rates are zero and 0.25.
