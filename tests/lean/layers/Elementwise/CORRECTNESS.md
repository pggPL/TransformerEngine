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

## Public admission and gradients

`--correctness Elementwise:Admission` executes the three public constructors,
`forward`, the transient fuser and its autograd backward. The registration
stub calls the actual custom implementation. `partition` checks Bias
sharding at group sizes one and two. `valid_iff_python` combines this
constructor projection with the extracted call guards on keyword arguments,
extras, parameter materialization and contiguity under compilation.
`public_gradients` checks evaluation aliases, gradient and bias slots,
custom backward selection and which saved mask the backward consumes.
The projections use dense accelerated tensor contracts, no autocast, a
representative floating coefficient and no external quantizers.

`unfused_failure_iff` checks a boundary outside the value theorem. The
constructor accepts `Dropout(1.0)`. For one FP32 element in training,
the unfused Python branch samples with keep probability zero and then
divides by zero, assuming the Bernoulli operation succeeds. The test
contrasts training and evaluation at probabilities 0.25 and 1.0. It draws
no conclusion about the fused kernel at 1.0.

## Block quantization

`--correctness Elementwise:Recipes` compares 468 pairs with a preceding
block quantizer. It varies the two dtypes, rank class, backward override
and 13 [block formats and options](../../blocks.py). The result requires
the native Bias reduction and quantization kernel to support the selected
layout. The override or vector case suppresses gradient quantization.
