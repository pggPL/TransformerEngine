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
