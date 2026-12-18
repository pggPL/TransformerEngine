<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Packed cross attention with the DPA child

`--correctness MHA:Attention` checks one FP16 training configuration.
The tensors use BSHD, two batches of 128 tokens and hidden width 512.
Eight query heads and four KV groups have width 64. There is one rank,
no mask, no biases, no dropout, no normalization, no rotary embedding
and no activation checkpoint. Both maximum lengths are explicit. Each
length tensor has three int32 entries, with valid contents assumed.

[check_attention.py](check_attention.py) runs MultiheadAttention and
the public Linear projections. Its `--edge` mode serializes the actual
DPA constructor arguments, forward controls and tensor views for
[DPA:Projection](../DPA/check_projection.py). The latter builds DPA and
checks the selected fused call, including the packed KV axis, in its own
process. Query is a dense view of the query projection. KV is a dense
view with shape `[2,128,4,2,64]`. DPA returns a dense context to the
output projection. Its cotangent comes from that projection's backward.
Autograd through dense views is modeled by inverse reshapes.

The hidden input and query weight produce Q. The encoder and a different
weight produce packed KV. In backward, `m.input a.out g` is the dContext
from the output projection's NN GEMM. DPA pulls this cotangent back to
three independent slots. The query branch consumes dQ, while the encoder
branch consumes `m.join dK dV`. The `split` hypothesis states that pairing
this joined tensor with any packed KV direction gives the sum of the K
and V pairings with their respective slices.

[MHAAttention.lean](MHAAttention.lean) composes the projected operands
with `DPAProof.Projection.public_contract`. The output and five gradient
slots agree for eager and compiled execution. Pairing those gradients
with simultaneous directions for hidden states, encoder and all three
weights gives the pairing with the composed directional derivative.
Projection GEMM and its local adjoint, KV slicing and its adjoint join,
and DPA's native contracts are hypotheses. The proof idealizes arithmetic
and assumes successful allocation, tensor casts and kernel dispatch.

`derivative` specializes this pairing identity to a real normed vector
space. It proves `HasDerivAt` for the loss on the extracted compiled
output along any five differentiable input and parameter curves at zero.
Its additional `Smooth` premises are local derivative rules for a GEMM,
the K and V slices, attention and the linear loss. They apply to the
idealized operators. The theorem does not differentiate FP16 rounding.

Both Linear paths execute the Python implementation, with the compiled
op intercepted at its argument boundary. The fake helpers run on tensor
specs. Compiled context setup combines real outputs and saved tensors
with the context attributes from the fake forward.
`metadata` checks three sets of 13 projection slots and all 43
DPA slots against independent references. It also checks that the dense
DPA query gradient, KV gradient and context flatten to the corresponding
projection interface, identifying GPU zero with the projection device.
`packed` applies the packed-gradient reconstruction proof at unit inner
stride, for both storage reuse and copies. These are checks on the
Python dispatch and metadata, without invoking a compiler or CUDA.
