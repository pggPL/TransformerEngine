<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# MLA query up-projection

For input `x` and weight `w`, set `v = encode(RMSNorm(x, γ))`. The output is
`quantize(RoPE(v wᵀ, cos, sin))`. Backward undoes the rotation on the
incoming gradient and uses the saved normalization statistics to compute
`dx` and `dγ`. A separate weight gradient is returned only when both fused
accumulation and delayed weight-gradient computation are off.

[MLASpec.lean](MLASpec.lean) defines the operations and that reference.
[projection_correct](MLA.lean) proves the wiring for arbitrary values under
the normalization, encoding, projection, rotary and linear-backward contracts.
The optional weight gradient describes the logical result of the helper.
The proof does not check buffer writes, queue state or numerical accuracy.

[extract.py](extract.py) runs the Python forward and backward of
`FusedMLAQUpProjFunction` with the `FusedMLAQUpProjRopeQuant` wrapper.
The 64 traces vary batch size (1 or 3), plain or MXFP8 operands, centered
gamma, fused accumulation, delay and the sequence-parallel flag on one rank.
The sequence and input width are 64. Each of three heads has 96 plain and
32 rotary channels. The extractor also checks rejection of TP size 2 and
LayerNorm. The native kernels and the linear backward helper are abstract.
