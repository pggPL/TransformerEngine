<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNorm and RMSNorm

`norms_correct` proves that the extracted forward and optional backward
return the row-wise normalization, input gradient and affine gradients.
LayerNorm subtracts the row mean and returns a bias gradient. RMSNorm
uses the second moment and has no bias. `norms_derivative` relates those
returned gradients to the directional derivative of the extracted forward
paired with any upstream gradient, for positive epsilon and either gamma
convention. Both theorems assume four exact real kernel contracts.
`contracts_consistent` exhibits kernels satisfying them.

`extract.py` runs the public module classes and their `ops.basic` parents
separately. It follows construction, inherited forward, the single-operation
fuser, argument packing, saved tensors, and autograd backward. The 768
traces combine both classes per normalization, gradients on/off, both
gamma modes, eager/custom op implementations, FP32 with and without BF16
autocast, leading shapes `(2,)` or `(2,3)` and normalized shapes `(5,)`
or `(5,7)`. Input and upstream gradient independently use dense or
quantized storage. Python checks shapes, dtypes, dequantization and SM
margins. Lean quantifies over arbitrary flattened real matrices in the
resulting expressions.

The extraction trusts PyTorch stubs, tensor views preserving element
order, and effective operand values after dequantization and casting. It
excludes rounding, initial parameter values, output quantization, fusion
rewrites, ONNX export, Dynamo tracing, storage lifetimes and CUDA
implementation correctness.
