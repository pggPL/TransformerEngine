<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNormLinear storage

[NormLinearMemory.lean](NormLinearMemory.lean) checks the eager public
layer, autograd context, normalization dispatch, GEMMs and delayed
weight-gradient queue. The 1,024 assignments vary LayerNorm or RMSNorm,
returning the normalization output, FP8, grad mode, input and weight
gradient requests, bias presence and trainability, fusion into `main_grad`
and delay. Norm parameters are trainable. The common
[projection contracts](../Linear/MEMORY.md) define X, Y, W, B, QX,
QY, QW and the assumptions about storage, scratch and releases.

## Forward

For m rows and k input features the baseline adds 2k bytes of gamma
and another 2k of beta for LayerNorm. Let S be 8m bytes for FP32 mean
and inverse standard deviation, or 4m for RMSNorm. Let U be X for a
public norm output, otherwise zero. The private GEMM activation A costs
QX with FP8, or X in BF16 unless it aliases U. Let V be QW with FP8
and zero otherwise.

The forward peak above baseline is S + U +
max(direct activation + norm scratch, A + max(separate quantization scratch,
V + max(weight quantization scratch, Y + forward scratch))). A is direct
unless FP8 follows a returned BF16 norm output. The unused scratch terms
are zero. No-grad returns retain Y + U above baseline. Training adds S,
V and A if wgrad needs it or the norm output is returned. The original
input, gamma, weight and bias save slots alias the baseline.

`frozen_return` checks a subtle lifetime. With FP8 and a frozen weight,
requesting the norm output raises forward end storage by X + QX.
The function returns the BF16 result and also saves its private FP8 copy.

## Backward and queue

Backward starts with forward end storage plus Y and, if requested, X for
the incoming norm gradient. Both are contiguous BF16. The linear dgrad GEMM always produces X for
norm backward. Wgrad follows the common projection schedule. An immediate
wgrad may clear a private activation before norm backward.
`clear_bytes` proves that this frees its data, leaving four scale bytes
for FP8. This assumes successful eager `clear_tensor_data`. If a norm
output was returned, its incoming gradient is added into a fresh X.
The GEMM output remains live. The norm kernel produces another X and
gradients matching its parameters. The final input gradient is retained
only on request.

The [shared Lean model](../Linear/LinearMemorySupport.lean) takes the
maximum over preprocessing, dgrad, immediate wgrad and norm backward
with individual scratch bounds. The norm stage includes the optional
addition. A delayed job retains A plus QY in FP8 or A plus Y in BF16.
An exposed BF16 norm output is already included in U. `memory` checks
both phase peaks, the separate queue drain, the overall peak and the
surviving gradients. The count follows the actual missing bias gradient
in the [frozen-weight case](README.md#known-counterexample).
