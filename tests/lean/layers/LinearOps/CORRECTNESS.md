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
