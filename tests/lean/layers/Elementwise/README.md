<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Bias, ConstantScale and Dropout

[extract.py](extract.py) executes the eager Python methods with symbolic dense tensors.
[Elementwise.lean](Elementwise.lean) checks the extracted outputs and gradients using
real arithmetic.

- **Bias** runs the pack, compute and context methods through the eager
  `FusibleOperation` wrappers, including the fallback when the native input gradient
  is absent. Rank one uses a copied gradient. For ranks two through four, the
  extractor checks the reduction axes and Lean models one column with an arbitrary
  number of rows. The native contract gives the sum of incoming gradients and
  the quantized input gradient. The value proof checks the previous quantizer and
  the FP8 backward override. The derivative proof requires any selected quantizer
  to preserve the incoming gradient.
- **ConstantScale** checks both multiplications and the directional derivative at
  an arbitrary element.
- **Dropout** covers evaluation and both training branches for FP32, FP16 and
  BF16, with and without a multiple of 16 elements. The derivative uses a fixed
  mask. The fused contract assumes that the two native calls apply the same
  scaled mask to input and incoming gradient. For the unfused path, the weighted
  mean of the dropped and kept results recovers both values for `0 ≤ p < 1`.

The model assumes initialized parameters, successful eager execution, contiguous
inputs, faithful saved tensors, disabled autocast and offload, and `0 ≤ p < 1`.
It excludes native arithmetic, RNG quality, rounding, quantized input storage,
compilation, tensor parallel setup and memory ownership.
