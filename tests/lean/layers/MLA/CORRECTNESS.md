<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fused MLA query up-projection

`backward_adjoint` proves that the Python backward of
`FusedMLAQUpProjFunction` with `FusedMLAQUpProjRopeQuant` gives the adjoint
of the local differential in [MLACorrectness.lean](MLACorrectness.lean).
The directions vary input, gamma and weight together. RoPE tables are
fixed. The proof composes three local adjoint laws with
[projection_correct](MLA.lean). Encoding and output quantization use
straight-through derivatives. The projection uses the encoded activation.
This idealization excludes rounding and the derivative of discrete codes.
It also treats projection backward as a linear map of its cotangent.
Actual quantization of that cotangent need not be linear. The in-place
rotary backward assumes exclusive access to its writable tensor. If
`dq.reshape(...).contiguous()` aliases `dq`, no other reader may depend
on its earlier contents.
For fused or delayed weights the theorem requires the committed increment
after draining to be the child's logical gradient. The trace checks the
queue pop and destination of the GEMM. It does not prove a native write.

## Metadata boundary

Neither wrapper registers a separate fake function. [correctness.py](correctness.py)
executes both Python wrappers twice per [profile](README.md). One run enters
the actual Linear backward implementation at the delegated call, the
other substitutes Linear's actual fake helper on tensor specs. The proof
covers these helper interfaces. It makes no claim that Dynamo admits MLA.
The abstract native contracts supply contiguous normalization buffers,
FP32 statistics, MXFP8 storage, projection outputs, rotary and GEMM
metadata. `query_and_saves` independently specifies both query payloads,
both scale layouts and all seven saved slots. `real_gradients` checks
the three output slots of interest, including the absent weight gradient.
Python checks the other 15 entries are absent.

`fake_matches_real` holds with delay off for both settings of fused
accumulation. `delayed_unfused` proves a boundary case. With delayed
computation and no fusion, the implementation queues a GEMM and returns
no weight gradient. The helper fake reports a weight-shaped tensor.
Linear's own compilation guard excludes a nonempty weight store and fused
accumulation. MLA directly calls the real helper.

## Public checks

[check_admission.py](check_admission.py) executes the support predicate
with a cleared cache, feature flags 0 and 1, missing frontend and versions
1.26.9 and 1.27.0, symbolic comparison with compute capability major 10,
and optional cuDNN kernel. [MLAAdmission.lean](MLAAdmission.lean) proves
the support and training checks separately. The training guards cover
group presence, rank count above one, RMSNorm, the optional Triton kernel,
weight type, missing rowwise attribute and swizzled normalization scales.
The abstract normalization normally emits the expected MXFP8 activation.
A missing attribute or swizzle is injected to test the guard. Profiling
assumes passing native shape and dtype contracts and a usable kernel.
The support predicate is a separate API. Its success is not checked inside
the autograd function.

`column_view_iff` checks the symbolic scale view of `wrap_mxfp8`. If
the native column scale payload has exactly `s*b/32` unpadded rows,
`32 ∣ s*b` and `b > 0`, reshaping it to `(s/32, b, heads, width)`
preserves the number of rows exactly when `32 ∣ s`. The shape
`s=1, b=32` illustrates the distinction. The theorem makes no claim that
cuDNN accepts this shape. Width divisibility and the other native layouts
are separate preconditions.

## Delivered weight gradients

`fake_matches_iff` gives the exact metadata criterion over the profiles
above. The helpers agree iff delay is off or fusion is on.

[check_training.py](check_training.py) replays the Python
`backward_linear` adapter with the real `LinearBwdArgs` defaults and
`_linear_backward_impl`. For delayed jobs it checks one enqueue, invokes
`TransformerEngineBaseModule.backward_dw` on a one-weight owner and checks
one hook and an empty store. The trace records GEMM operand identity,
returned dW, writes to grad or FP32 main_grad, and the MCore marker. It
runs the MXFP8 quantizer methods with abstract storage allocation and
checks the same encoded cotangent reaches both GEMMs. An existing
`grad` and an absent one are both tested. Batch size, weight precision,
delay, fusion, SP on one rank and the overwrite attribute also vary.

[MLATraining.lean](MLATraining.lean) instantiates the wrapper's operations
with the native model and this extracted adapter. `helper_contracts` and
`committed_adjoint` discharge the Linear and increment assumptions of
the earlier theorem. Native GEMM, RMSNorm and rotation/encoding semantics
and the local adjoint laws remain contracts. `delivery` allows an arbitrary
addition operation. `repeated` assumes exact commutative addition and
ordinary PyTorch accumulation of returned gradients. It adds the two
logical buffers over arbitrary finite runs which drain each job before
the next step. Interleaved outstanding jobs, concurrent owners, split
parameters and distributed synchronization are outside this model.

The adapter leaves `origin_weight_overwrites_main_grad` at its default.
Even with `w_q.overwrite_main_grad = True`, a fused write adds to the old
buffer. Under cancellative group arithmetic `overwrite_iff` gives equality
to a fresh write exactly when the old buffer is zero. For example, an
old value of one and a zero contribution leave one. The MLA signature
does not expose Linear's explicit overwrite setting.

## Rotary gradient and incoming storage

[check_rotary.py](check_rotary.py) runs the wrapper's backward up to the
Triton launch. It executes the Python bodies of the Q rotary kernels one
active lane at a time under a symbolic Triton model. It checks the source
and destination offsets and the barrier before stores. The two profiles
use `(s,b,heads,width,rotary) = (64,3,3,128,32)` and
`(256,1,128,192,64)`. Each covers all rotary pairs at the first and last
tokens and heads with `BLOCK_H = 1`. The forward Triton kernel supplies a
reference for the rotation performed inside the fused cuDNN forward.

[MLARotary.lean](MLARotary.lean) proves that the extracted two-component
backward is the adjoint of that reference under exact arithmetic. This
uses independent left and right sine and cosine entries. It assumes
the native forward has this convention and does not model autotuning,
rounding or hardware synchronization.

For a split rotary suffix with more than one pair, `preserved_iff`
characterizes when the original gradient survives for every input.
A dense reshape followed by `contiguous()` can share the caller's storage.
The kernel writes interleaved results back into its argument. With only
entry 1 of the suffix nonzero, entry 1 becomes zero for **all** tables
because its inputs were entries 0 and `rotary / 2`. An independent
buffer preserves the original gradient. This is a conditional aliasing
result, assuming in-place stores execute as modeled.
