<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Bias, ConstantScale and Dropout metadata

[correctness.py](correctness.py) executes the checkout's Bias pack and
context methods and both paths through forward and backward compute.
[ElementwiseCorrectness.lean](ElementwiseCorrectness.lean) checks agreement
on the result, input gradient and bias gradient. The 288 paired settings
vary input and bias independently over FP32, FP16 and BF16, vector versus
batch input, previous quantizer, FP8 enablement, backward override and the
non-TN flag. The extractor also checks that no tensor is saved.

`layout` gives the promoted dtype and shapes for output and bias gradient.
`fresh_dx` characterizes the explicit gradient returned upstream.
`delivered` applies the real fuser fallback to the incoming gradient when
the op supplies no replacement. The model assumes dense inputs, an incoming
gradient matching the output, broadcast-compatible bias, successful
compilation and the [Linear allocation contracts](../../metadata.py).
The quantizer uses Float8CurrentScaling.

ConstantScale and Dropout have no dedicated fake methods. Their actual
eager forward and backward methods generate trees of primitive calls.
Under the contracts in [OpsMeta.lean](../Activations/OpsMeta.lean),
`eager_correct` proves metadata for the output, gradient and saved mask.
Evaluation preserves identity and saves a missing mask. Training uses a
dense mask or a packed byte mask of length `numel / 8` under the fused
kernel contract. The extractor tests both alignment branches for all
three dtypes with dense inputs, autocast and offload disabled, a requested
backward and a representative coefficient or dropout probability of 0.25.

The proofs assume faithful extraction and primitive implementations.
They exclude arbitrary views, kernel arithmetic and RNG quality.
[Value and derivative proofs](README.md) treat the scale and probability
symbolically. [Memory proofs](MEMORY.md) give the lifetime assumptions.
