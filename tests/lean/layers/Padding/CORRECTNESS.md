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
