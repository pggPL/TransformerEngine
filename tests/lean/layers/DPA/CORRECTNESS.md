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

## Joint public profile

[check_joint.py](check_joint.py) executes the public DPA and
`FusedAttention` constructors and forwards, the padding decision,
`get_attention_backend`, and the three gradient and three metadata
paths described below. [DPAJoint.lean](DPAJoint.lean) connects this
single trace family to the independent layout and derivative formulas.
`public_contract` shows that admission is equivalent to successful
execution with the specified value, gradient tuple, adjoint identity
and 43 metadata entries on all three custom-op interpretations.
`nonempty` gives a witness in the model.

The shared domain uses fresh caches, FP16 cross attention in BSHD,
sequence lengths 128, batch two, eight local heads, four local groups,
width 64, training, enabled gradients, SM90 and cuDNN 9.23. It varies
TP size 1 or 2 with matching global heads and groups, post-scale bias,
learnable offset, maximum logits and dropout. Three adverse switches
request three global groups, change V width to 32 without changing
the constructor, or reject the native plan. Flash and unfused backends
are disabled. Each of the eager, compiled and checkpoint traces must
give the same admission predicate. On admitted inputs the compiled
op is also run separately through real, fake and mixed setup.
Checkpointing takes the eager fallback. The metadata comparison concerns
the corresponding operation without checkpointing.

`offset_derivative` folds an arbitrary list of these calls with the same
learnable offset. It pairs the sum of the delivered offset gradients with
an arbitrary direction and obtains the sum of the loss derivatives.
`order_independent` covers permutations of the calls. This assumes
zero initial gradient, additive pairing, exact accumulation once per
call and a fixed native operator, including the randomness used by replay.

The base class, allocator, separate layout detection, bucket identity,
native support query, graph execution and autograd services use contracts.
In particular, the witness assumes native support. The independent
projections below vary more settings, each under its own preconditions.

## MultiheadAttention projection

[check_projection.py](check_projection.py) reads the constructor and
forward arguments emitted by [MHA](../MHA/check_attention.py) for one
packed cross-attention profile. It checks shapes, strides, dtype and
operand roles against the DPA tensors and supplies the full call to the
checkout's DPA. It checks both eager fallback predicates and the identity
of the packed tensor received by the fused child. The native F16 plan
is assumed available. The outer projection and its local derivatives
are covered by [MHA:Attention](../MHA/ATTENTION.md).

[DPAProjection.lean](DPAProjection.lean) checks that the eager and
compiled logical results at this packed KV boundary equal the separate
Q/K/V result of the matching joint profile. `public_contract` supplies
the value and adjoint on all three logical inputs. `slots` checks the
43 metadata entries under the packed layout, with `boundary` exposing
the Q, packed KV gradients and the flattened context. `packed_gradient`
checks the dense strides and applies the packed alias criterion to the
eager split reconstruction on those storage views. This profile fixes
FP16 BSHD, two sequences of length 128, H = 8, G = 4 and D = 64 on one
rank. It has no dropout, bias, sink or replay. It requires the same
native operator after logical unpacking. THD tensor- and sequence-parallel
profiles in MHA have separate preconditions.

`ports` is quantified over independent Q, K, V and dContext values.
The query and encoder projections have the same flattened width in this
profile. The extractor checks their distinct roles as well as both
length-vector identities. MHA supplies the actual output projection's
input gradient for dContext. The DPA backward receives the matching
per-head view of that tensor. Its returned dQ and the joined dK and dV
are the incoming cotangents of the query and encoder projections.
This composition assumes that flattening preserves the pairing, that
joining K/V is adjoint to their split, and that the native backward
implements the local attention adjoint at the saved inputs.

## Public admission and caching

[check_admission.py](check_admission.py) executes the constructor and
forward method, including the checkout's window checks, with a stub base,
parameter allocation and child modules. [DPAAdmission.lean](DPAAdmission.lean)
proves properties on separate finite projections.

* `constructor` checks effective TP size (1 or 2, or a provided group of
  size 4), local GQA count, common or split head widths, learnable and
  fixed offsets, and tracker and fork selection with SP and dropout.
  The Python check also checks the scale and child attributes.
* `valid_iff_python` covers the product of 15 invalid-input switches
  around THD cross attention with 8 heads, 4 GQA groups, TP 2, width
  64 and explicit lengths. The switches perturb divisibility, attention
  type, mask, window, device, dtype, K/V extent, Q/K width, V width,
  KV groups, THD padding, offset dtype, softcap, V presence and backend
  availability. A legal call must reach the selected child.
* `cache_hit` runs two calls through the real `AttentionParams.__eq__`.
  The first selects fused and the second would choose Flash on a miss.
  The projection varies invalidation, recipe, unrelated FP8 dictionary
  state, training, Q and V gradient requests, grad mode and checkpointing.
* `graph_break` characterizes the public eager fallback, including FP8
  recipe flags, CP, replay, THD, layout detection and RNG tracking.
  `fused_break` separately covers the child fallback for unavailable
  registration, CPU offloading, FP8, CP, FA2 backward and score callbacks.
* `context_parallel` traces a call from constructor to Flash dispatch for
  P2P, all-gather, all-to-all, hierarchical 2 × 3 CP and no CP, varying
  THD or BSHD, diagonal, cap, layer number and scale. The proof checks
  world and subgroup sizes, lengths, and effective settings. The trace
  also checks rank and stream forwarding. CP collectives are a child
  responsibility.

These are projection-specific proofs. The constructor uses eight global
heads, the cache uses plain SBHD and the graph test controls the global
recipe. Backend capability filters and arbitrary tensor values are outside
this admission model.

## Backend selection and FP8

[check_backend.py](check_backend.py) executes `get_attention_backend`,
`get_fused_attn_spec` and the MXFP8 cuDNN support check.
[DPABackend.lean](DPABackend.lean) covers four separate projections.
The common configuration uses training, BF16 model precision, two
sequences, eight heads, four KV groups, width 64, recent FA2/3/4
available, default environment settings and no CP or inference.
The native graph probe returns either the requested family or a miss.

* `backend` checks the three availability flags, highest usable Flash
  version and the final dispatch for THD on SM90 and SM100. It varies
  token gaps, dropout, maximum logits, learnable offset, softcap, one
  or two splits and probe success. It includes rejection and the SM100
  preference for FA2 with dropout.
* `deterministic` checks fused availability on SM89 and SM90 given a
  successful probe. It varies determinism, backward, offset, THD versus
  BSHD and sequence lengths 8191 and 8192 on opposite sides of the
  SM90 deterministic THD backward cutoff.
* `recipes` characterizes FP8 backend selection for delayed, current,
  MXFP8, block scaling and NVFP4 recipe flags on SM90, SM100 and SM120.
  The projection varies FP8 MHA, offset, maximum logits, THD versus BSHD,
  cuDNN 9.23.1 versus 9.24.0 and native availability. Recipe predicates
  are supplied independently of the recipe constructor.
* `probe` checks QKV, O, dO and dQKV dtypes, scaling mode and the
  input and scale layouts for the first three recipes with E4M3 forward
  and E5M2 backward. It varies incoming quantization, THD versus BSHD
  and current scaling output precision. The other recipes are marked
  absent by the extractor following their exclusion in `recipes`.

These are filter and descriptor checks. Kernel acceptance, FP8 arithmetic
and FP8 backward execution remain separate obligations.

## Head padding

[check_padded.py](check_padded.py) executes the padding decision,
including the second backend probe and its cache. It also executes
the public wrapper, `_pad_qkv_head_dim` and `_trim_output`.
[DPAPadded.lean](DPAPadded.lean) checks when the preferred padded
backend was unavailable for the original widths. The probe contract
uses fused preference if both fast backends are available. The cache
projection varies explicit invalidation, packed status, training and
the fused backend environment flag on a second lookup.

The public profile uses Q/K width 64, V width 32, 64 or 128, BSHD or
THD and an eligible fused child, with optional checkpoint and maximum
logits. Python checks per-head slicing and the unmodified scale.
`similarity` proves that the padded dot product agrees with the original
one for every pair of rows. `trim_adjoint` proves the pairing rule for
incoming gradients. This uses exact zero extension, coordinate-preserving
reshape and zero-annihilating scalar multiplication. Remaining backend
derivatives and replay use their child contracts.

## Packed input and gradient aliasing

[check_packed.py](check_packed.py) executes `_unpack_packed_qkv` and the
eager dense `SplitAlongDim.forward` and `.backward` methods.
[DPAPacked.lean](DPAPacked.lean) checks input exclusivity, required
operands, inference exclusion, rank, packed axis, lane count and final
stride on BSHD and THD profiles. The Python check also checks the
derived layout and logical Q/K/V order.

The backward projection uses symbolic head count H, width D and stride s
of the dimension following the split axis. It assumes that PyTorch
unsqueezes the cotangents with stride Hs for axis -3 and Ds for axis -2.
Gradients either share storage with lane offsets iHD or iD, or differ by
allocation, stride or a nonzero first offset. `reconstruction` identifies
the view path and checks concatenation order on the copy path.
`alias_iff` proves that every address on the view path agrees with
the intended gradient exactly when s = D or s = 1 respectively. This
uses positive H and D and storage large enough for both interpretations.
Dense packed backend gradients satisfy these conditions.

The internal helper also accepts a non-dense counterexample
(`singleton_KV`). For THD, packed KV shape (1, 2, 1, 1) and axis -3,
use K and V cotangents from `torch.arange(3.)` with shapes (1, 1, 1),
strides (3, 2, 1) and storage offsets 0 and 1. Calling autograd on the
two views from `_unpack_packed_qkv` yields [0, 2] instead of [0, 1].
This demonstrates a failure in the helper. Generation of these incoming
strides by a public attention backend has not been established.

## Unfused attention

[check_unfused.py](check_unfused.py) runs the ordinary FP16 path with
SBHD, BSHD or THD inputs. It checks logical axes of both batched matrix
products, the output shape and softmax call. The extracted tree records
THD conversion, grouped-head duplication, bias placement, scaling,
softcap, sink expansion and removal, mask handling and dropout.
[DPAUnfused.lean](DPAUnfused.lean) proves that the tree agrees with the
independent formula. It proves which input and parameter gradients are
present and derives the pairing identity by reverse traversal.

This assumes ordinary PyTorch autograd composes local adjoints. Layout
changes preserve logical coordinates. The native operators supply local
JVPs and VJPs at fixed mask and randomness, including summation for the
adjoint of duplication and expansion. The trace uses batch 2, four heads,
two or four KV groups, sequence lengths 3 and 5, distinct test widths,
layer number 2, scale 1/8, softcap 0 or 4 and dense pre- or post-scale bias
or no bias. The case with both bias flags set selects pre-scale bias.
The THD case uses a padding mask and the dense cases use a causal mask.
Mask construction, ALiBi, inference, FP8 emulation and auxiliary maximum
logits are outside the unfused trace. There is no separate fake forward
for this module. The [softmax checks](SOFTMAX.md) cover the registered
softmax operators.

## Flash attention

[check_flash.py](check_flash.py) executes `FlashAttention.forward`
with FA2, FA3 and FA4 kernel recorders. It checks dense or variable-length
entry points, operand and result shapes, alias splitting when compiling,
offsets, causal flag, scale, dropout and softcap. It runs the actual
`PackTensors`, `UnpackTensor` and `_MaskTHDPaddingGrad` forward and
backward functions. [DPAFlash.lean](DPAFlash.lean) proves how dense
padding and THD gaps transform the result, incoming cotangent and Q/K/V
gradients. The pairing proof moves these transforms across the kernel's
local adjoint. THD perturbations are projected onto real token lanes.

These are BF16 self and cross attention profiles with four heads, width
64 and two sequences. Dense inputs can be SBHD or BSHD. Inter-sequence
padding is tested with FA3 and FA4. Dropout is enabled only with FA2,
and softcap only with FA2 or FA3 without dropout. Packing and unpacking
are assumed adjoint for valid indices, zero-fill masking self-adjoint,
and layout transformations coordinate-preserving. External Flash kernels,
their fake metadata and autograd, mask generation, CP and KV caching are
outside the trace.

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

The DPA traces read the seven gradient slots in the order Q, K, V, bias,
offset, packed QKV and packed KV. Run `--correctness DPA` or the full
suite to check this order against the checkout's actual registration
using [registration.py](../../registration.py) and `Registration.backward`.
The individual `DPA:Projection` and `MHA:Attention` targets assume this order.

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

For all 15 layouts, `routes` checks the value and routing of dQ, dK,
dV, bias and offset gradients on direct eager, compiled and reentrant
checkpoint paths. The trace runs both methods of `_CheckpointFunction`,
including replay. Positional Q/K/V gradients return through its result
tuple. Bias and offset use the keyword tensors' accumulated gradients.
The extractor compares the resulting operand and gradient expressions
across layouts. `coverage` checks the completed layouts of all three
routes. For packed gradients, the real backward reconstruction must start
at the first view and recover the allocator's shape and strides. Packed
values are observed as their logical Q/K/V components. This assumes
that split and stack are adjoint and that views use the indicated storage.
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

## Comparison with Linear

| Obligation | Result and boundary |
|---|---|
| Admission, constructor, forward and backward | The joint profile checks one nonempty domain from the Python constructor to gradients. Other format, recipe, TP, SP and CP checks are separate projections. Their Cartesian product is unproved. |
| Compilation and metadata | Fused real, fake and mixed setup agree on the traced slots. FlashAttention's external fake and autograd implementations require contracts. Unfused uses PyTorch and registered softmax primitives. |
| Caches and replay | Source checks cover selection, head padding and reentrant recomputation. External inference state, graph plans, RNG replay and CP collectives require child contracts. |
| Counterexample | The packed split helper needs a stride precondition. Its witness has not been reached through a public backend. |
| Linear-specific state | DPA has no projection weight, delayed weight-gradient queue, main-grad overwrite protocol or cached quantized weight. The learnable offset has an ordinary parameter gradient. |
| Open numerical work | Native FP8 attention arithmetic and kernel error bounds remain open. The offset accumulation theorem uses exact addition. |
