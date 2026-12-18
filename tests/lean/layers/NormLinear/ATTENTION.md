<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# FSDP2 in pre-normalized MultiheadAttention

[check_attention.py](check_attention.py) executes MHA construction,
forward and packed projections in self and cross attention. It extracts
the LayerNormLinear request, its input and output widths, the projection
slot used by DPA, the source of K/V and the visible output slots. A
second projection of the encoder supplies cross-attention K/V.

[NormLinearAttention.lean](NormLinearAttention.lean) uses
`NormLinearFSDP.real_result` and `NormLinearFSDP.fake_result` on those
requests. The observed metadata includes public outputs, the input
projection's saved and restored state and all five gradient slots.
`MHA.Sharding.agree_iff` proves that these composed traces agree
exactly when the parameters are BF16 or FP8 is active. With FP32
parameters and FP8 off the backward dgrad failure propagates even
when the normalized output is also returned. The fake helper still
predicts successful gradient metadata.

The profile uses THD with 32 rows, hidden size 256, eight 16-channel
heads, four GQA groups, fused parameters, bias, one TP rank, BF16
activation dtype, no microbatch cache and no FP8 boundary payloads.
It varies RMSNorm or LayerNorm, parameter dtype, returned bias and
normalization. The other sharding flags and assumptions come from the
[LayerNormLinear FSDP2 proof](CORRECTNESS.md#fsdp2-and-mixed-dtype-backward).
The remaining children are assumed to succeed and agree on metadata
for the same projection slots. Their saved and gradient lists are
concatenated for observation. The proof does not certify FSDP
communication or compilation of the full MHA graph.

## Unsharded training with a weight workspace

`cache_iff` substitutes `NormLinearChecked.impl` and
`NormLinearChecked.fake` at the same projection. It uses the two child
slot theorems and parity criterion under their current-scaling contracts.
The Python trace verifies that a missing, first or subsequent microbatch
flag reaches each projection unchanged, with FP8 disabled or enabled at
the Linear children. The MHA boundary payloads stay BF16.

With FP8 and FP32 parameters a fresh workspace or an uncached training
save exhibits the child's logical dtype discrepancy. A subsequent
microbatch with an existing valid workspace agrees. The proof checks
the cached workspace and the saved weight in the composite trace even
when the returned MHA slots match. The child contract assumes the
validity of an existing cache entry. Numerical output equality and
whether Dynamo admits the entire graph remain separate questions.
