<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# TransformerLayer and DropPath correctness

## Public inputs and child composition

`check_children.py` executes the checkout's TransformerLayer constructor
and forward, including public LayerNormMLP construction, dispatch and
tuple unpacking. It assumes well-formed attention outputs and stubs the
MLP operator at its dispatch boundary. These are separate finite products.

| Theorem | Cases | Checks |
|---|---:|---|
| `Public.constructor` | 128 | Layer type, parallel restrictions, fused QKV requirement for accumulation |
| `Public.call` | 1,024 | Sequence splitting, invalid mask types and boolean padding masks for self and cross attention |
| `Public.routing` | 4,096 | Child normalization, QKV interleaving, bias, residuals, activation, gamma and microbatch flags |
| `Public.communication` | 256 | Effective MLP overlap flags against the separate LayerNormMLP constructor proof |

The parent sees an 8 × 2 × 64 hidden tensor, four heads and FFN size 128.
The binding to the MLP child uses 16 flattened tokens and BF16 parameters.
The mask check uses causal self attention and unmasked cross attention as
controls. It exercises the Python guards even for an encoder with no cross
attention. The routing product maps every parallel request to a legal
encoder with no post or final normalization, so 2,304 configurations are
distinct. Checkpoint forwarding to each attention call and the encoder
argument are checked during extraction. The overlap product assumes
initialized BF16 Userbuffers, one or two ranks and no cuBLASMp. These
are parent dispatch checks under child contracts. They do not model mask
contents, full child admission, THD packing, communication or AMP.

`Public.children` evaluates the extracted graph with both attention
stages implemented by the [MHA and DPA composition](../../Composition.lean)
and the MLP stage by [LayerNormMLP](../NormMLP/NormMLP.lean). It uses the
observed MLP normalization, ReLU or SwiGLU, centered gamma and optional
residual policy. The proof expands the FC1 and FC2 matrix products,
including broadcast output bias, for arbitrary real matrices and the
admitted layouts. Unread fields in a fixed-size stage record use the
reference bias or normalization as defaults. The missing FC2 bias gradient
does not affect these forward fields. The theorem assumes the attention
projection and backend contracts, GEMM contracts, exact addition,
compatible child dimensions and common final normalization. It connects
the idealized forward semantics. Each extraction's dtype, shape and
training assumptions still apply separately.

## Reverse mode

`Reverse.transformer_backward` runs the [extracted Python graph](README.md)
over tapes. For any direction and output cotangent, differentiating their
scalar objective at zero gives the pairing of the pulled-back gradients
with that direction. This covers every successful extracted layout, both
training flags and all fusion and export flags. Rejected layouts have no
output to differentiate. `Reverse.dropPath_backward` also applies separately
to DropPath.

Each tape holds the primal curve, its tangent and a pullback into the
original inputs and parameters. `Reverse.Role` distinguishes the hidden
input, encoder input, each stage's norm, projection parameters and output
bias, and the final norm. Flatten each group into a common sufficiently
wide real vector, with unused coordinates zero. `broadcast` sums cotangents
with the same bias index. `fanIn` adds contributions to every shared role,
including branches using a normalized residual, shared hidden input in
parallel attention and MLP, and the encoder supplied to cross-attention.

The proof assumes the child tuple conventions in `Contracts` on tapes,
differentiable child kernels with local JVP and adjoint laws in
`Reverse.Contract`, and ordinary reverse-mode autograd semantics. Each
child receives one group of parameters and an optional encoder argument.
Projection output bias is handled explicitly. The index map, masks and
random draws are fixed along the direction. Dropout includes keep scaling.
Multiplication and division here have a constant right operand. The
theorem concerns ideal real arithmetic with positive keep probability.
It does not verify CUDA numerics, RNG generation, gradient storage,
autograd scheduling or the implementation of a child's backward.

## MLP pullback and frozen FC2

`check_pullback.py` traces the public encoder and residual helper for
64 flag assignments. It marks the incoming MLP tensor, including its
skip alias, as an independent input and records the child output, bias
broadcast and normalized residual in that expression. It runs the public
child dispatch and then its [symbolic eager operator](../NormMLP/README.md)
with the selected flags. The trace covers both fusion choices, each weight's
trainability, bias on and off, and both serial skip connections. Parallel
attention uses the legal pre-normalization skip. This duplicates some
assignments. The profile uses LayerNorm, ReLU, no output norm, checkpoint,
dropout, path masking, sharding, accumulation or delay.

`Pullback.pullback_iff` proves the directional derivative of this extracted
block with a separate attention tangent in parallel mode. It binds the
normalized cotangent to the residual path, sums the returned bias cotangent
across tokens, and uses the actual MLP backward theorem. It assumes
the MLP norm and activation derivative contracts, exact GEMMs, fixed frozen
weights and a linear perturbation at this boundary. In a bad configuration
the predicted derivative is correct only when the missing bias term pairs
to zero with the chosen direction. `missing_iff` locates the missing
parameter gradient exactly at enabled bias with parallel attention and
frozen FC2. This violates the local adjoint contract assumed above.

```python
import torch
import transformer_engine.pytorch as te

m = te.TransformerLayer(64, 128, 4, activation="relu", bias=True,
                        parallel_attention_mlp=True, hidden_dropout=0,
                        attention_dropout=0, params_dtype=torch.bfloat16)
m.layernorm_mlp.fc2_weight.requires_grad_(False)
x = torch.arange(64, device="cuda", dtype=torch.bfloat16).repeat(16, 2, 1)
m(x.requires_grad_()).sum().backward()
print(m.layernorm_mlp.fc2_bias.grad)
```

On an RTX 5880 Ada this printed `None`. Both serial controls and the
trainable parallel control returned 64 copies of 32. After a runtime
fix the target is delivery in all enabled-bias cases and an unconditional
directional derivative under the same kernel contracts.

## Metadata

Neither class has its own custom fake implementation. `Shapes.transformer_metadata`
runs the extracted program on two possibly different backends and proves
equality of observed result, optional saves and optional gradient metadata,
including shape, strides, dtype, device and alias labels. `Shapes.Local`
requires equal observations on inputs to propagate through each primitive
and child, including the child's bias and normalized return slots. Thus
the theorem checks composition under local real/fake agreements. It
does not establish these agreements in PyTorch or enumerate the saves
internal to a child.

`correctness.py` additionally runs the checkout's DropPath forward with
symbolic 3-D extents on a dense FP32 CUDA profile. `mask_and_alias` checks
the random draw shape, shift, in-place floor, scaling and multiplication,
and checks identity aliasing when disabled or evaluating. As in the
value extraction, the two rates are zero and 0.25.
