<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNormMLP gradient delivery and fake metadata

## Fake and real operator boundaries

`correctness.py` executes the checkout's eager forward and backward
implementations on symbolic tensors and separately runs the corresponding
fake methods on `TensorSpec` inputs. Each execution uses its own saved state
and the actual context setup. `metadata` compares 25 ordered slots per
profile, comprising four outputs (including optional norm and two workspace
slots), 14 raw saves with alias labels, and seven incoming-argument gradients.
`rebuilt` proves that flattening materialized buffers and resolving aliases
against a common lookup produce equal metadata.

The 624 profiles vary normalization, three bias modes, optional returned
norm, each weight's trainability and all 12 activations with two GELU fusion
choices. `Profile` restricts the comparison to uncentered gamma and no
checkpointing. The extractor merges equal activation profiles only after
comparing their traces. It uses dense BF16 CUDA tensors with symbolic
2-D token and feature extents, FP32 normalization statistics and a doubled
FC1 width for gated activations. It assumes native shape, dtype and stride
contracts, trainable input, norm and available bias parameters, ordinary
immediate weight gradients, and no AMP, FP8, debug or distributed execution.
The compared fields are presence, shape, layout, dtype, device and saved
alias labels. The returned FC2 bias is a public wrapper identity.

Metadata equality alone permits the [missing FC2 bias gradient](README.md)
in both implementations. For a separate FP8 current-scaling counterexample
with FP32 weights and BF16 autocast, see the
[shared fake weight analysis](../NormLinear/CORRECTNESS.md).

## Tensor and sequence parallelism

`correctness_parallel.py` adds 384 training profiles with
`set_parallel_mode=True`, tensor parallelism and optional sequence
parallelism. It varies LayerNorm or RMSNorm, ReLU or SwiGLU, both flags
for returning normalization, both weight trainability flags and three
bias modes. The other assumptions of the metadata comparison apply.
The extractor sets up partitioned weights and enables an external FC2
bias addition in the applied case, as in the constructor.

`Parallel.metadata` checks all 25 raw slots. `visible` derives local
shape `[m, k]` for the output and input gradient. The optional norm
has `[m * r, k]` only when gathered under sequence parallelism.
Here `r` is the group size, `m` the local token count, `k` the hidden
size and `h` the local FFN width after activation. The Python branch
assumes multiple ranks. The shape algebra needs only a positive size.

`communication` checks the expression tree reaching both forward
GEMMs, both input-gradient GEMMs, the optional weight-gradient operands
and the norm backward that produces the returned input gradient.
`norm_input` and `adjoint` evaluate the traced communication on real
vectors. For each token block, the input to norm backward is the sum
of all shard contributions plus the local residual cotangent, or the
sum of every consumer's cotangent for a gathered norm. The adjoint law
pairs the block's output and optional norm tangents with their cotangents
and accounts for the resulting input gradient, child parameter pairings
and broadcast FC2 bias. A separately returned bias remains an identity
outside this objective.

The proof assumes exact all-gather, all-reduce and reduce-scatter, with
local adjoint contracts for the projection shard and normalization.
Under sequence parallelism only the owner reads the reduced block.
Replicated outputs count once and have consistent cotangents across
replicas. Each coordinate block has `m * k` entries. The result excludes
Userbuffers, symmetric reductions, external parameter synchronization,
timing of asynchronous operations and NCCL implementation details.

## Weight updates

The extractor compares 9,216 eager traces with direct backward on the same
inputs. It runs the public forward method, autograd entry points, the
checkout's queue and `backward_dw`. It checks symbolic GEMM operands and
accumulation coefficients, observes writes to distinct buffers and checks
the returned, input, norm and delivered bias gradients on success.
`scheduling` specifies the number of queued calls, weight returns, hook
calls, writes before queue draining, and the final ordinary and
`main_grad` writes, including partial updates on failure.
`no_early_main` checks that delaying both GEMMs defers their writes.

`UpdateProfile` uses LayerNorm, ordinary gamma, returned normalization,
ReLU, SwiGLU or either GELU path, all bias modes and both checkpoint
settings. It varies trainability and overwrite flags independently per
weight, fusion, delay, first microbatch (True, False or None), and empty
versus populated ordinary weight gradients. None and False have identical
observed schedules. The trace starts with an empty queue, fresh bias
gradients and preallocated main buffers. It assumes ordinary autograd
accumulation, inert hooks, no dummy gradient flags and no concurrent
backward calls. For successful schedules, `delivered_derivative` reads
the new contribution from the destination, subtracting its old value on
accumulation, and proves the directional derivative under the
[value proof's contracts](README.md) outside the missing-bias case.
The arithmetic is over reals and ignores rounding.

## Delayed gradient counterexample

The public constructor documents a call to `backward_dw` when delay
is enabled and imposes no requirement to train both weights. One backward
followed by one such call is enough to reproduce the bug.

```python
import torch
import transformer_engine.pytorch as te

m = te.LayerNormMLP(
    32, 32, activation="relu", bias=False, params_dtype=torch.bfloat16,
    delay_wgrad_compute=True,
)
m.fc1_weight.requires_grad_(False)
x = torch.zeros(16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
m(x).sum().backward()
if m.need_backward_dw():
    m.backward_dw()
```

The expected result is a gradient for FC2 only. The call raises
`RuntimeError: Pop empty queue. No distributed environment detected.`
Each trainable weight queues one GEMM. `need_backward_dw` checks whether
delay is enabled, and `backward_dw` pops twice unconditionally.
`queue_fails_iff` characterizes the failure for either or both frozen
weights. Delayed training of both weights and all four immediate controls
succeeded on an RTX 5880 Ada with TE 3.1.0.dev0, PyTorch
2.16.0a0+cba4a42aa4.nv26.12, CUDA 13.5 and `NVTE_TORCH_COMPILE=0`.

`partial_write` captures the fused case with exactly one frozen weight.
The first pop writes the trainable weight's `main_grad` before the second
pop raises. The hook is skipped. A 16-case GPU control used both delay and
first-microbatch flags and all trainability combinations. It set both
BF16 buffers to 5, each input row to 16 ones followed by 16 negative ones,
FC1 to a matrix with first column one and other columns zero, and FC2 to
identity. The trainable weight's entry [0, 0] changed from 5 to 16 on the
first microbatch and to 21 on accumulation. The frozen buffer stayed at 5.
The controls checked both complete matrices.

After a runtime fix, retain the frozen-weight profiles and replace the
failure characterization with successful draining and delivery of each
requested gradient.
