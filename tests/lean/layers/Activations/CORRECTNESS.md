<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Activation metadata

[correctness.py](correctness.py) runs the checkout's pack, compute, setup and
backward methods. [ops_meta.py](ops_meta.py) sends symbolic tensors to the
custom op's real compute method. It independently runs the fake method with
`TensorSpec` arguments. The real side assumes native output shapes and
dtypes. The fake side uses TE's fake functions and inner tensor creation.
The shared [Linear metadata model](../../metadata.py) records absent slots,
references, device, dense layout, dtype, quantizer role and inner buffers.

[ActivationsCorrectness.lean](ActivationsCorrectness.lean) checks agreement
on the result, auxiliary output, retained input and input gradient for the
13 unscaled classes in [the value proofs](README.md). The 14,976 paired
configurations include redundant settings. They cover FP16, BF16 and FP32,
inputs in compute precision, FP32 or Float8CurrentScaling, optional gradient
tracking, input caching, neighbor quantizers, quantized incoming gradients,
both non-TN flags and interleaving by two where supported. Independent
allocation formulas check result and input gradient widths, compute dtype
and FP8 buffers. Interleaving suppresses input gradient quantization.
`saved_alias` characterizes when the saved tensor is the packed input.
`saved_roundtrip` uses the fuser's flattening and slicing theorem with
arbitrary surrounding payloads.

For the private `BackwardActivationBias` fusion, 96 paired configurations
exercise the selector, packing and both backward methods for GELU and ReLU.
They include FP32 incoming gradients, cached activations and FP8 gradients.
The extractor checks rejection with a dequantized backward override.
`bias_layout` gives the bias gradient shape and compute dtype.

The six scaled or extra-input classes have no dedicated fake methods.
Their eager methods produce expression trees. [OpsMeta.lean](OpsMeta.lean)
proves by induction that any implementation satisfying the primitive
contracts produces their reference metadata. `eager_correct` checks output
width, input gradient, optional row or gate gradient and saved references.
It assumes dense FP32 tensors, compatible broadcasts, no quantizers and a
requested backward pass. SiLUGate always returns its gate gradient here.

These results assume faithful symbolic execution, successful admission,
compatible positive dimensions, contiguous storage and native allocation
contracts. A symbolic middle dimension represents a rank-independent batch
prefix. References track object identity at the compute boundary. The
proofs exclude arbitrary storage views, offload, compiler internals, kernel
numerics and unmodeled quantization recipes. See [MEMORY.md](MEMORY.md)
for lifetime assumptions.
