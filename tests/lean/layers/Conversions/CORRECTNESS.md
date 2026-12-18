<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# L2Normalization and Quantize metadata

[correctness.py](correctness.py) executes the single-operation fuser
through the [shared registration harness](../Norms/FUSER.md).
The [value proofs](README.md) give the arithmetic and quantizer contracts.

## L2Normalization

`L2Checks.dispatch` proves an independent metadata specification for eager,
compiled fallback and real and fake operators registered for forward,
backward or both. `same_metadata` compares the two full registrations.
The real trace executes the `jit.py` Python bodies on shape and dtype
proxies. The fake trace executes both registered fake implementations.
Both use three symbolic dimensions, FP32 or BF16, training or inference,
and independently dense or quantized input and upstream gradient.

Training saves the original input or a decoded copy and a last-axis FP32
reciprocal norm with a singleton trailing dimension. The proof checks
the optional input gradient, absence of parameter gradients, input alias
and count of saved tensors cleared only in eager mode. `admission`
checks keyword rejection and the noncontiguous dense input guard under
compilation at argument packing, independently of the shape probes.

`effective_gradient` specializes the extracted value derivative to the
active metadata path for a dense input and an optionally decoded upstream
gradient. It assumes positive epsilon and real arithmetic. The two traces
use the same compute methods under the registration harness's argument
and result preservation checks.

## Quantize

`Quantize` has no registered custom op. The trace checks registration
absence and records output and optional gradient from eager and compile
fallback under each of 128 flag assignments, with `high_precision` and
`dequantized` as override witnesses. `QuantizeChecks.metadata` and
`fallback` prove the result under the chosen recipe contract. The two
quantizers preserve logical BF16 shape, producing fresh same-shape byte
data and a single FP32 scale with the appropriate quantizer role.
`.alias .inp` denotes the operand of the respective pass, including the
incoming cotangent on backward. The trace requires no saved tensors.

The trusted primitives include tensor operations, dispatcher and
autograd stubs, recipe state and the quantizer factory. The illustrative
two-buffer layout does not cover all formats. The theorems exclude
delayed scaling, global FP8 effects, differentiation through quantization,
offloading, multi-op fusion, numerical rounding, JIT compilation and CUDA.
