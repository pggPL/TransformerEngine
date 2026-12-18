<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# L2Normalization and Quantize

`extract.py` runs the two `ops.basic` classes through the single-op fuser
using [the shared symbolic environment](../Norms/fuser.py).

- `l2_correct` follows the Python bodies in `jit.py` to tensor operations.
  Under exact real arithmetic it proves the last-axis normalization and
  gradient for arbitrary rows, using dequantized operands where requested.
  `arithmetic_consistent` exhibits such operations. For dense operands and
  positive epsilon, `l2_derivative` identifies the returned gradient with
  the derivative of the paired extracted output along any direction.
  Python checks training and inference, dense and quantized input and
  upstream gradient, FP32 and BF16, shapes `(2,5)` and `(2,3,5)`, and eager
  and custom op implementations.
- `quantize_correct` proves that FP8 mode and the two direction flags select
  the respective quantizers. It checks bypass for already quantized operands,
  suppression of backward quantization by a recipe override, and absence
  of backward in inference. The two quantizers must realize their specified
  value maps. Python replays all 128 flag assignments on a BF16 `(2,5)`
  profile in eager mode and the compile fallback, with `high_precision`
  and `dequantized` as the nonempty override cases.

The extraction trusts PyTorch stubs, casts, recipe and quantizer factories,
and the mapping from tensor operations to Lean. It excludes numerical
rounding, global FP8 state updates, differentiation through quantization,
offloading, multi-op fusion, JIT compilation and actual device execution.
