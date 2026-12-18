<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Activation operations

[extract.py](extract.py) loads the checkout's classes from `ops/basic/activation.py`,
`swiglu.py` and `silu_gate.py`. It executes the forward and backward pack, compute and
context methods for 13 unscaled operations and the two fuser methods for the other six.

[Activations.lean](Activations.lean) checks the generated terms against the kernel names
and parameter order in [ActivationsSpec.lean](ActivationsSpec.lean).

- `plain_correct` checks the native operands, cache selection and quantizer routing.
  It covers GELU, GEGLU, GLU, QGELU, QGEGLU, ReLU, ReGLU, SReLU, SReGLU, SiLU,
  SwiGLU, SiTUGLU and ClampedSwiGLU. `plain_derivative` uses the native directional
  derivative at the given input with quantization disabled. It proves that inverse
  permutations of the input and its gradient preserve this derivative.
- `scaled_correct` checks both scale-gradient requests for ScaledSReLU, ScaledSwiGLU,
  ScaledSiTUGLU and ScaledClampedQGeGLU. `scaled_derivative` assumes that the native
  scaled kernels apply the row multiplier, scale the input gradient and optionally
  return the dot product of the unscaled result and incoming gradient.
- `gate_value` and `gate_derivative` cover SiLUGate at one element. `clamped_value` and
  `clamped_derivative` cover ScaledTanhSReLU on a row of arbitrary width, including
  zero input, positive clamp scale and a frozen or trainable row multiplier.
  These proofs use the usual derivative contracts for sigmoid and tanh and tanh(0) = 0.

The extractor assumes prepared parameter fields, contiguous FP32 inputs, faithful saved
tensors, and a requested backward pass. It checks ordinary layout and, where supported,
a block size of two with three blocks per half. It treats the matching reshape and
transpose sequences as inverse permutations. Arithmetic uses exact reals. Cache
quantization stands for an arbitrary effective round trip. Constructor validation,
native numerics, hardware rounding, aliasing, compilation, offload and grouped MLP
fusion are outside this model.
