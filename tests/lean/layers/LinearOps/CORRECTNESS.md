<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# BasicLinear and ops.Linear metadata and accumulation

[correctness.py](correctness.py) runs the constructors on symbolic compatible
shards, then executes pack, compute, setup and backward on independent real
and fake paths. The 4,800 paired assignments include redundant cases.
They vary the following choices.

- BasicLinear, ops.Linear without bias, with separate Bias or with the
  `ForwardLinearBiasActivation` selector applied to the linear and bias pair
- Local, row or column tensor parallelism and the two sequence parallel modes
- FP16, BF16 or FP32 compute, input and weight in compute precision or FP32,
  both non-TN flags, plain or Float8CurrentScaling with either backward
  override or none
- No backward, bias only, input, weight or both linear gradients, with a bias
  gradient whenever its stage runs backward

The row-parallel ops.Linear constructor puts a collective after its local
stages. The extractor runs the actual AllReduce or ReduceScatter eager
methods in both directions, checks the forward identity choice and assumes
the underlying collective layout contracts. These methods have no separate
fake path. The fusion selector can retain separate stages.

[LinearOpsCorrectness.lean](LinearOpsCorrectness.lean) checks agreement on
the output, auxiliary and saved operands, quantized gradient passed by Bias,
and input, weight and bias gradients. Slots include presence, references to
packed input or weight, dense strides, device, dtype, quantizer role and
inner buffers. Independent formulas give output and gradient layouts and
which gradients are returned before autograd filters them. In particular
BasicLinear computes an input gradient on a weight-only backward. Sequence
parallel shape recovery uses a positive group size and divisibility in the
row case.

`accumulation` extends the [local value proof](README.md) to a list of
microbatches with arbitrary initial `main_grad` under `Joint.TexContracts`.
It requires a trainable weight with main-gradient accumulation enabled and
overwrite disabled. The earlier conditional overwrite counterexample still
applies.

The metadata model assumes faithful symbolic execution, successful admission,
dense inputs and parameters, an incoming gradient matching the result, and
the [Linear primitive contracts](../../metadata.py). It excludes arbitrary
views, external neighbor quantizers, quantized parameter storage, offload,
main-gradient writes in the compiled path, other recipes, compiler internals,
distributed arithmetic and kernel numerics. See [MEMORY.md](MEMORY.md) for
lifetime assumptions.

## Public admission and gradients

`--correctness LinearOps:Admission` runs the checkout's constructors and
standalone `forward` through the actual transient OperationFuser, including
registration, reset and pre-forward hooks, context preparation and autograd
backward. A stub dispatcher invokes the registered Python implementation.
For each projected configuration `valid_iff_python` relates explicit rules
to the extracted decisions.

- 1,024 constructor projections encode dtype, parallel mode, singleton
  group, divisibility of either width, SP and presence of bias. The plan
  records which width is sharded and where the reduction executes.
- 8,192 call projections vary extra inputs, kwargs, unmaterialized
  parameters, delayed scaling under compilation, gradient requests and
  missing main buffers in local BF16 calls.
- 1,024 local BF16 projections check the backward frontier, fallback to
  eager when accumulation runs, presence of gradients, marker, alias with
  the detached main buffer and input protection from eager clearing.

These are separate projections. They do not prove every cross-product of
Python arguments, device support, initialization or dispatch internals.
The model assumes a faithful mapping from divisibility and ownership flags,
correct saved tensors and a valid recipe state factory. The explicit
`overwrite_iff` condition matches the earlier counterexample.

## Parallel values and differentiation

`--correctness LinearOps:Parallel` checks rank-local forward, input, weight
and bias gradient expressions against an independent matrix specification.
The 1,080 public calls span five parallel modes, BasicLinear and ops.Linear
with or without bias, the gradient requests, compilation when available
and plain, ordinary FP8 or either backward override. Delayed scaling uses
the ordinary FP8 value contract in eager mode. Initial quantizers come
from the roles requested by the op. Effective quantization is deterministic
and uses a common row and column value. Distributed primitives satisfy the
shared [collective contracts](../../collectives.py).

Row SP in BasicLinear quantizes the incoming gradient before gathering.
In ops.Linear the separate collective gathers the gradient first.
The row-parallel bias is added locally before reduction. In column SP,
dequantized backward reads the original local input for the weight gradient.
`derivative` relates unquantized backward to the directional derivative of
the measured output over any number of ranks. It assumes linear input
gather along that direction and the two collective adjoint identities.
The readout accounts for the convention on replicated outputs.

## Block quantization

`--correctness LinearOps:Recipes` adds 7,800 paired BF16 metadata checks,
including the 13 [block formats and options](../../blocks.py), all five
parallel modes, the two backward overrides, post-GEMM bias, fusion selection
and FP32 sources. It proves which operand is saved by reference and whether
the retained allocation starts with row or column data. These are compute
contracts on compatible shapes. They assume the quantizer factory, hardware,
GEMM and collective support for the chosen variant. The value theorem above
does not extend to independently rounded row and column data.

## Recomputed forward

`--correctness LinearOps:Replay` runs the distributed recomputation context
and reuses one OperationFuser across both passes in 1,920 settings. Python
compares the output and requested gradient terms to a fresh execution.
Lean checks both backward boundaries and proves that a plan is reused
exactly when the boundary is unchanged. The cache holds one or two plans.
This assumes stable recipe and parameters, identical effective quantizers,
and ordinary or reentrant tracking during the first pass. The test does
not implement a checkpoint engine or verify RNG and amax restoration.
These operations expose no first-microbatch weight cache or delayed
weight-gradient queue.

## Userbuffers

`--correctness LinearOps:Userbuffers` checks the registered fusion rules,
both selected implementations and the communicator lookup in BasicLinear.
It compares successful tensor expressions to the ordinary parallel path
for 512 settings under both UB and cuBLASMp contracts. The input requests
a gradient. The FP8 communicator exists, with or without a second set for
unquantized compute. Native overlap, initialization and device support
are assumptions.

With either FP8 backward override, forward skips overlap but backward can
still select it. In this domain `missing_iff` characterizes the lookup
failure. For example, take column TP with SP, weight frozen, eager training,
high-precision backward and only FP8 communicators. With `comm_name="qkv"`
backward asks for `qkv_dgrad` with `use_fp8=False` and raises `KeyError`.
The proof distinguishes that case from a missing SP configuration.

## FP8 storage and FSDP gradients

`--correctness LinearOps:Storage` compares another 3,200 real and fake
pairs for BF16 compute with independently prequantized Float8 inputs and
weights. `Packed.saved` specifies exactly when each saved operand is a
reference to the argument. This compares returned metadata and object
identity at the compute boundary. It assumes supported operand layouts
and makes no claim that saved aliases keep the same physical buffers.

An additional 2,560 public eager calls test this distinction. On TN-only
hardware with ordinary FP8 training, enabling the weight gradient can drop
the caller's row data. In `localTN` the input needs no gradient and a
standalone BasicLinear needs only a weight gradient. The fuser marks the
input `_do_not_clear`, but forward still changes its usage. A subsequent
`update_usage(rowwise_usage=True)` raises. `reuse_iff` also covers column
SP, which protects this layout. The argument retains transposed data.
This result assumes successful transpose generation and concerns eager
object reuse, excluding any copying at the custom-op boundary.

`main_grad` checks 1,024 public calls for the FSDP refresh hook, rejection
of missing buffers, accumulation, overwrite and the accumulation flag.
The supplied old and fresh buffers have distinct storage. Detachment
shares the destination. The hook is assumed to return the indicated
buffer or `None`. No FSDP communication implementation is modeled.

## Comparison with module Linear

`LinearOpsPublic.training_iff` relates the public admission rules to the
joint result, storage protocol and fake slots on one common projection.
It covers local BF16, plain or current FP8, independent trainable tensors,
optional bias, compile selection and main-gradient flags. In the 1,024
backward configurations Python compares all public tensor expressions,
main-buffer writes and alias indicators with the value extraction.
Lean uses the same flags for both. The value contract filters input and
bias gradients by their requests. `delivered` checks the three raw slots
before that filtering when the custom backward runs. The admissibility
guards are a separate abstraction of the call boundary.

`initialization` in the storage suite adds 1,280 BF16 constructor and
reset cases with two ranks for TP, both initial devices and optional RNG
tracking. It checks the Kaiming call and its fork scope, local sizes,
Float8 layout, parameter identity on reset, workspace preparation calls
and the missing-quantizer error after a recipe reset. Parameter wrapping,
RNG state, workspace allocation and in-place quantization are contracts.

| Status | Boundary |
| --- | --- |
| Source checked | Local joint theorem, separate distributed values, derivative, replay plans, FSDP writes and real/fake layouts above. |
| Inapplicable | No first-microbatch weight cache control, delayed gradient queue, returned input or returned bias option on these APIs. |
| Counterexamples | Main overwrite with retained grad, FP8-only Userbuffers under a backward override, caller FP8 row layout on TN-only hardware and scale changes across calls. |
| Open dependencies | Real dispatcher, arbitrary chained ops and view aliasing, checkpoint and offload engines, device kernels and collective support. Per-block values require separate row and column rounding contracts. |

The projections are finite over branch choices. Each proof states its
own shape and primitive assumptions. Their union does not quantify over
all combinations of the module Linear configuration space.

## Joint distributed training

`--correctness LinearOps:Training` checks 7,680 configurations over the full
product of the five parallel modes, three layer variants, four precision
policies, three independent gradient requests, compilation switch, direct
or reentrant execution and four main-buffer states. The latter distinguish
ordinary autograd, fused addition, overwrite and a missing buffer.

The direct path executes the public layer. The reentrant path executes a
no-grad forward then a replay through the same fuser. The extractor checks
equal outputs and no main-buffer writes before backward. Inputs and
materialized parameters are dense BF16. Both paths assume a stable recipe
and the collective and deterministic quantizer contracts above. The
profile excludes Userbuffers, block and delayed recipes, prepacked
operands, FSDP hooks and hook-driven offload.

The extractor compares every returned tensor term with the matching
full-gradient trace. It emits the independent dispatch, rejection,
delivery, alias and write decisions. `JointOps.training_iff` applies
the distributed theorem to these traces and compares the raw result,
including new main-buffer contents, with the no-alias specification.
When a weight gradient is requested, only ordinary delivery and fused
addition satisfy the complete protocol. Unused main buffers have no
such restriction.

`dispatch` also captures two interactions. The separate reduction in
row-parallel ops.Linear prevents both custom passes. Enabling main
accumulation prevents the custom forward even for a frozen weight.
With a frozen linear prefix and trainable bias, the custom backward
can still run on the bias alone. `split_passes` gives a column-parallel
example with high-precision backward.

`JointOps.training_iff` also relates real and fake slots to the gradient
deliveries whenever custom backward is selected. It uses the same
parallel mode, layer, precision and gradient requests, with no AMP,
non-TN support and the shape assumptions of the metadata proof.

## Current-scaling recipe changes

`--correctness LinearOps:Refresh` executes two forward/backward pairs on
the same layer. It records the input, weight and gradient settings at the
quantization calls. The 1,536 configurations cover BasicLinear and
ops.Linear, optional bias, standalone or persistent fusers, compilation
selection, power-of-two scaling and HYBRID or E4M3 formats. The second
pass can request high-precision backward. The model uses the actual
[recipe and quantizer constructors](../Conversions/correctness_recipe.py)
with standard dataclasses, compatible hardware and dense BF16 tensors.
It checks argument values at Python dispatch, excluding numerical output,
Dynamo graph generation and GPU execution.

`fresh_iff` characterizes when all used settings reflect the second
recipe. A standalone BasicLinear with HYBRID followed by E4M3 still
sends the second gradient to an E5M2 quantizer. Standalone calls refresh
the power-of-two flag. Reusing the fuser can also keep that flag stale.
An intervening pass with FP8 disabled or switching to high-precision
backward restores agreement on the settings used in this projection.

`changed_iff` also checks an outstanding backward. The second forward
and backward can run before the first backward. A standalone BasicLinear
first requesting ordinary scales, then power-of-two scales, can use
power-of-two scales in the first backward as well. The gradient quantizer
in the saved context shares mutable settings with the layer. The probes
execute both backwards outside FP8 autocast. For the sequential ordering
they also check agreement with running backward inside the corresponding
region. `both_iff` combines the requirements on both invocations.
