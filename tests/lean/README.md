<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Linear gradient checks in Lean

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
  Enqueueing leaves the physical weight buffers unchanged. Each successful
  `backward_dw()` removes one pending job.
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

## Connection to the implementation

[layouts.py](layouts.py) checks the operands and transpose flags of all three
GEMMs. [extract.py](extract.py) runs the checkout's Linear setup, real and
fake backward, GEMM wrapper, gradient queue and selected routing statements
on [abstract tensors](abstract.py). It enumerates separate sets of flags
for weight, bias, input gradient and cache access, then emits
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
