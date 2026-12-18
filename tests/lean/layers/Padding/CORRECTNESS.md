<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fp8Padding and Fp8Unpadding adjoints

`RowLayout.adjoints` proves both transpose identities on the extracted
forward and backward routes. Padding with zero rows and taking the original
prefix are adjoints for any row pairing that annihilates a zero first
operand, including the usual dot product. The induction handles arbitrary
groups and lengths. It assumes the row-kernel contracts and compatible
input and cotangent shapes.

The public methods disable Dynamo and have no separate fake definition.
`correctness.py` executes the checkout's methods with abstract tensors.
`RowMetadata.metadata` specifies the output, saved lengths and gradient
request, and optional input gradient. Aligned inputs preserve the original
descriptors, including strides. Otherwise allocation yields dense rows on
the same device with the requested dtype. The context stores no tensors.
`fake_real` proves agreement given these allocation and kernel metadata
contracts. It assumes that input views and contiguous conversions succeed.
It does not establish dispatcher support for native row kernels. Python
traces use three groups, width seven, BF16 and alignment four.

## Recipe selection

`PaddingAdmission.lean` checks the split-count assertions against arbitrary
lists. Positive alignment is an external precondition. The extractor runs
both constructors and two forwards with all pairs of ordinary, MXFP8, NVFP4
and custom recipes, with and without a caller alignment. It uses 0, 1 and
7 groups and distinct symbolic representatives for the three possible
alignment sources. The public layers retain the first alignment. A later
change of recipe does not change it. Assume the same caching behavior on
other sizes. Paired layers need matching effective alignments.

`same_iff` proves that the identity route applies exactly when every group
is already aligned. `grouped_alignment` proves that rounding guarantees any
required multiple on all group sizes exactly when that multiple divides
the chosen alignment. In particular, one token rounds to 32 under the
default MXFP8 alignment. Native grouped MXFP8, block FP8 and NVFP4 GEMMs
require multiples of 128. Use a compatible explicit alignment when feeding
these paths. Device-side enforcement is outside the proof.

## Directional derivatives

`RowLayout.Derivative.directional` differentiates both forward outputs
paired with their incoming gradients. Each derivative is the pairing of the
input direction with the corresponding extracted backward result. Assume a
symmetric row pairing linear in the first argument, matching input and
direction shapes per group and a fixed layout. It uses `HasDerivAt` over the
reals. No trainable parameters or weight-gradient queue enter either layer.

`RowLayout.public_pair` checks both layers in training with matching first
and current recipe settings, caller alignment and dense descriptors. It
derives the padded lengths from the actual output blocks, proves forward
and backward round trips and both directional derivatives, and compares
the resulting output, saved lengths and gradient slots for fake and real
children. The original input and the trimmed output cotangent share one
shape. The padded output cotangent and unpadding input share the other.
