<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Linear gradient and compilation checks in Lean

Run this CPU check from the repository root with Python 3.10 or later, elan
and Git. The first run downloads the pinned Lean and Mathlib dependencies.

```bash
(cd tests/lean && lake update && lake exe cache get)
bash qa/L0_lean/test.sh
```

With a prebuilt Mathlib for Lean 4.34.1, export its `LEAN_PATH` before
running the script to reuse it. The script runs selected Python source from
the checkout. Run it in an isolated environment without credentials.

## What the tests check

- [Policy.lean](Policy.lean) checks that a requested gradient is delivered
  exactly once. A trainable bias still needs its gradient when the weight
  is frozen. A frozen bias must not receive a delayed gradient.
- [Queue.lean](Queue.lean) checks overwrite, accumulation and delayed writes.
  Enqueueing leaves the physical weight buffers unchanged. A successful
  pop removes one pending job.
- [Operator.lean](Operator.lean) compares one step with a reference operation
  under explicit GEMM, reduction and addition contracts. [Gradient.lean](Gradient.lean)
  relates the resulting buffers to the directional derivative of the outputs
  paired with their incoming gradients.
- [Runs.lean](Runs.lean) checks every modeled execution with FIFO ordering.
  [Complete.lean](Complete.lean) proves that a flushed execution exists for
  any finite list of microbatches sharing a local weight. After one fused
  overwrite followed by additions, `main_grad` equals the sum of the
  individual `dYᵀ X` products and gives the derivative of the summed loss.
  [Rounding.lean](Rounding.lean) bounds the accumulated error given local
  error bounds for the operations.

## Function contracts

Edit the preconditions and postconditions in [Contracts.lean](Contracts.lean).
[ContractProofs.lean](ContractProofs.lean) registers proofs with `@[spec]`.
Lean's experimental `mvcgen` tactic then checks the caller using those
contracts. The `step_spec` proof only needs the public effects below.

| Modeled call | Requires | Guarantees |
| --- | --- | --- |
| `linear` (forward and backward) | Kernel contracts, local weight, ordered writes, fresh cache on reuse | Reference output and logical state. Deferring a weight write adds one job and preserves its physical buffers. |
| `backwardDW` (delay enabled) | A queued job if the weight is trainable | Run the hooks and commit the oldest job if present. Preserve the logical gradients, cache and marker. |
| `step` | Linear preconditions and an empty queue | Return the reference output, leave the queue empty and put the reference gradients in the physical buffers. Run the delayed hooks iff delay is enabled. |

Logical gradients include all queued updates. The hook flag records the
call to the hook dispatcher. Its side effects are outside the model.
`empty_trainable` checks the failure case separately. Try changing the
guard in `step` from `a.cfg.w.delay` to `deferred a`. This loses the hook
call for a frozen weight and breaks the caller proof.

[delayed_grad.py](delayed_grad.py) wraps the checkout's
`_accumulate_delayed_grad` only during extraction. It checks shapes, dtype,
source rows, frozen parameters, and in-place addition to an existing grad.
It also runs on one, two and three parameter splits with independently
chosen trainability and prior gradients, twice per case. These are Python
checks over abstract tensors. Lean does not translate or prove the decorator.

## Fake and real metadata

[metadata.py](metadata.py) runs the checkout's forward, context setup and
backward on two independent sets of abstract operands. It checks both
compile guards on the modeled arguments before running the real path.
It emits two functions in `ExtractedMeta.lean`. The theorem
`fake_matches_real` in [Compile.lean](Compile.lean) checks their equality
for every generated configuration and all symbolic dimensions. Python also
checks the output's requested grad flag against the input flags.

The nine slots in [Metadata.lean](Metadata.lean) cover the forward output,
new workspace, four saved tensors and three backward results. Each slot
records absence, a named alias or a tensor. FP8 slots include logical dtype,
quantizer role and ordered inner buffers. Fresh native buffers are assumed
dense on the input device. Their strides follow from the shape. Aliases
refer to the original object. GPU tests compare actual strides.

The 124,416 configurations are the product of `AXES` in `metadata.py`.
They include plain and Float8CurrentScaling paths, two backward overrides,
FP16/BF16/FP32 activations, input and weight at activation precision or
FP32, optional and frozen bias, grad flags, cache and save policies,
primary FP8 weights, FSDP2 rematerialization and no-grad FP8 output.
Shapes are vectors or `[s, *mid, k]` with symbolic TP/SP size. One marker
represents the entire middle list, assumed to pass through unchanged.
Native GEMM, casts, allocation and collective shapes are contracts.
Hardware validity, other quantizers, Userbuffers, recomputation and the
contents of saved tensors are outside this metadata proof.

## Compilation guards

`dispatch` in [extract.py](extract.py) runs `Linear.forward` with instrumented
destinations and the two real guards. Its 65,536 cases vary compilation,
registration, grad mode, input grad, FP8 output, differentiable input
return, delayed or fused weight gradients, debug, distributed weight,
manual FSDP, CPU offload, quantized input and an unregistered quantizer.
The weight requires grad in this projection. Two more bits allow either
guard to report an additional rejection.

`unsupported_uses_fallback` proves that rejection selects the eager path
and excludes the compiled op. Graph breaks are assumed to return normally.
This covers the routing decision even for guard reasons outside the
metadata model. It does not prove that every new recipe accepted by the
guards is represented in `AXES`.

## Connection to the implementation

[layouts.py](layouts.py) checks the operands and transpose flags of all three
GEMMs. [extract.py](extract.py) runs the checkout's Linear setup, real and
fake backward, GEMM wrapper, gradient queue and selected routing statements
on [abstract tensors](abstract.py). The `DW` projection probes the enabled
store with an empty queue or two distinct jobs and a trainable or frozen
weight. It records failure, FIFO consumption and hook dispatch. The extractor
enumerates separate sets of flags for weight, bias, input gradient and
cache access, then emits
`Decisions.lean` in a temporary directory. Missing or ambiguous source
matches fail extraction. Lean checks the generated decisions against the
handwritten specifications. No generated table is checked in.

The projections include unreachable combinations. Their composition and
the mapping from Python to the model are assumptions. The proofs use
effective matrix operands, stable buffers, a fresh cache when reused and
no immediate weight write overtaking a delayed one. They assume correct
PyTorch operations and autograd, including splitting a gradient into
parameter views. The GPU tests in `tests/pytorch/test_numerics.py` and
`test_torch_compile.py` exercise actual parameter updates and compiled
execution. Hardware rounding bounds, quantization accuracy, distributed
communication, external gradient consumers and native kernels remain
outside the proof.
