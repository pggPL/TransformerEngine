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

An independent CPU check with the public TE import and PyTorch
`2.16.0a0+cba4a42aa4.nv26.12` reproduced `ZeroDivisionError` on
`te.ops.Dropout(1.0)(torch.ones(1, dtype=torch.float32, requires_grad=True))`.
Evaluation at 1.0 and training at 0.0 both returned one for the output and
the input gradient with a unit cotangent.

## Block quantization

`--correctness Elementwise:Recipes` compares 468 pairs with a preceding
block quantizer. It varies the two dtypes, rank class, backward override
and 13 [block formats and options](../../blocks.py). The result requires
the native Bias reduction and quantization kernel to support the selected
layout. The override or vector case suppresses gradient quantization.

## Bias partitioning

`--correctness Elementwise:Parallel` extracts the public constructor and
executes real and fake forward and backward for ranks one through four
with symbolic widths. It assumes dense BF16 tensors and a valid device.
`partitioned` covers any positive group size. `derivative` combines the
extracted per-column derivatives across ranks by the row-major bijection
from rank and local column to global column. It assumes equal shards,
the native reduction contract and exact incoming gradients.

`documented` proves agreement for every input with the specified local
width. `mismatch_iff` characterizes a boundary outside that contract with
ordinary broadcasting, no quantizer and the incoming gradient matching
the respective output. A one-column input and a two-column bias produce
width two in real addition but width one in the fake result. The gradient
slots are observed after fallback and before autograd shape correction.

## Comparison with module Linear

`ElementwisePublic.public_correct` connects Bias admission, the raw
gradient alias, dense BF16 metadata and unquantized column values.
`public_eager` uses the public aliases and saved-mask flags in the
primitive metadata result for ConstantScale and Dropout. `public_dropout`
relates the saved-mask flag to the value and derivative multiplier.

| Status | Boundary |
| --- | --- |
| Source checked | All three standalone APIs, Bias partition and derivative, training and evaluation aliases, value and mask handling, Bias real/fake dispatch. |
| Inapplicable | No SP option, weight cache, first microbatch, fused main-gradient buffer or delayed parameter gradients. Only Bias has a parameter and TP option. |
| Counterexamples | Unfused training at probability one. Broadcast beyond the documented Bias width gives inconsistent metadata. |
| Open dependencies | RNG quality and replay, fused arithmetic, offload hooks, arbitrary strides and implicit PyTorch casts require additional contracts. |
