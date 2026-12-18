<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# MultiheadAttention

## Forward contract

Start with `x = hidden_states`. If `input_layernorm` is on, replace `x` with
its normalized value. Project Q from `x`. Project K and V from `x` for self
attention or from `encoder_output` for cross attention. Apply the requested
Q/K normalization and rotary embedding, then compute
`z = output_projection(DPA(Q, K, V))` before adding the output bias `b`.

| Python option | Observable behavior |
| --- | --- |
| `qk_norm_type`, `rotary_pos_emb` | Apply each enabled transform to Q and K. V is unchanged. |
| `qk_norm_before_rope` | If both transforms run, true gives `RoPE(norm(q))` and false gives `norm(RoPE(q))`. The same order applies to K. |
| `checkpoint_core_attention` | Forward the flag to DPA. Checkpoint replay preserves the value under the DPA contract. |
| `return_layernorm_output` | Append `x` only when input normalization ran. |
| `return_bias` | Return `z` followed by `b` instead of adding `b` to `z`. |

| | No normalized input requested or available | Normalized input requested and available |
| --- | --- | --- |
| Bias added | `z + b` | `(z + b, x)` |
| Bias separate | `(z, b)` | `(z, b, x)` |

[MHASpec.lean](MHASpec.lean) defines `operands` and `output` independently.
[MHA.lean](MHA.lean) proves each part and combines them in `forward_correct`.
The two proofs split on five and four flags respectively. They share the
self/cross and input normalization choices. The seven semantic flags give
128 configurations. Forwarding checkpoint does not add a Lean case.

## Python coverage

`extract.py` runs the checkout's constructor, forward and DPA packed-input
unpacker. Channel tags check splitting, reshaping and head order in Python.
All 54 profiles must give the same symbolic expressions. They combine
SBHD/BSHD/THD, 1/2/6 KV groups for six query heads of width eight, split or
fused parameters (both fused orders), and the CPU-offload switch. THD uses
padding-causal masks and symbolic cumulative lengths. Dense cases use causal
masks. The input width is 128. Q/K normalization uses LayerNorm.

`check_arguments` compares the constructor and forward signatures with the
arguments supplied by the trace and the explicit lists left at defaults.
A new parameter needs a trace binding or an entry in the appropriate list.
Changes to default values or type annotations alone can pass this check.

The proof trusts extraction, the tagged view and split model, and the
contracts for projections, norms, rotation and DPA. It covers values in a
single-rank, non-FP8 forward. It leaves out backend admission, other shapes,
mask semantics, inference caches, actual offloading, gradients and numerical
accuracy. The layout checks are finite Python checks.
