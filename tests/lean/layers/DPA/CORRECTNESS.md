<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# DotProductAttention derivatives and metadata

The [routing proof](README.md) traces the public wrapper for Flash,
Fused and Unfused attention. `dispatch_adjoint` uses that extraction to
show that the selected backend receives each Q/K/V direction in the
corresponding port. It proves the pairing identity with that backend's
differential under its local adjoint and replay contracts. This assumes
that changing tensor values leaves the decision and layout fixed.
`dispatch_metadata` lifts agreement of child observations to the public
return, including backend rejection. For a checkpoint this requires the
same metadata transformation on equal child observations. Instantiate
observations with the whole forward, saved and backward metadata.

## Fused attention

[correctness.py](correctness.py) runs the checkout's `DotProductAttention.forward`
with an eligible F16 fused backend, an empty selection cache and explicit
lengths. It follows `FusedAttention.forward` into the eager autograd function
or the custom-op bodies. The real path runs the Python cuDNN graph
constructor, `_prepare_inputs` and allocations through `fused_attn_fwd` and
`fused_attn_bwd`. The fake path uses `_spec_view`, the forward and backward fake
functions and `TensorSpec.create_tensor`. A third path runs real tensors
through setup with the attributes returned by fake forward, as required
by the [registration helper](../../Registration.lean).

## Metadata

[DPACorrectness.lean](DPACorrectness.lean) proves agreement between these
three paths and the [independent layout formulas](DPACorrectnessSpec.lean).
The 43 positions cover the two custom-op output slots, 14 forward auxiliaries,
18 tensors after context setup, seven gradients and the two public output
slots. Each slot records presence, shape, strides, dtype and device. This
checks the effects of the context attributes on saved tensors and gradients.
Raw attribute dictionaries, pointers and autograd flags are outside the
comparison.

The 15 layouts combine BSHD, SBHD and THD with separate operands or
explicitly packed QKV or KV on either supported axis. Batch size is two.
Sequence lengths, token counts, head counts and widths are symbolic, subject
to positive compatible dimensions. The inputs are dense FP16 or BF16, with
optional post-scale bias and a learnable FP32 offset. The bias gradient
assumes a nondegenerate head or query dimension. The cases vary ragged
statistics for THD and optional maximum logits for dense inputs. Backend
eligibility, layout detection for separate tensors, no head padding and
matching unbucketed public dimensions are assumptions.

## Backward

For separate BSHD inputs, `routes` checks the value and routing of dQ, dK,
dV, bias and offset gradients on direct eager, compiled and reentrant
checkpoint paths. The trace runs both methods of `_CheckpointFunction`,
including replay. Positional Q/K/V gradients return through its result
tuple. Bias and offset use the keyword tensors' accumulated gradients.
`forward_adjoint` moves the projection onto active slots across the
pairing and proves the adjoint identity for the public output. Fix the
native configuration, including disabled operands and dropout mask, before
instantiating the forward and local differential contracts. A zero in a
disabled slot represents absence.

The primary output carries the loss. Maximum logits are auxiliary. The
trace assumes pairing-preserving reshape and flatten, transparent FP32
offset conversion, initial empty gradients, ordinary autograd accumulation,
and deterministic RNG replay at dropout 0 or 0.1 and attention scale 0.125.
The frontend profile uses version 92300 and the actual-length conversion
for padding. Native graph execution, descriptor binding, length conversion
and RNG state creation are abstract. The fused proof does not derive
cuDNN arithmetic, prove support predicates or cover
FP8, CPU offloading, inference, context parallelism, score modification,
alternative backward kernels or mixed-mask policies. See [routing](README.md)
for backend selection, [KV and THD](KV.md) and [softmax](SOFTMAX.md) for
the separate helper checks.
