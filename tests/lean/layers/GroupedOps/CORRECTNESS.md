<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fusible projection derivatives and metadata

`batched_derivative` and `grouped_derivative` use the [extracted operations](README.md)
with exact real matrices and the GEMM and reduction contracts. For arbitrary
input and output widths, rows and output cotangents, Lean differentiates the
scalar pairing with the actual forward expression along simultaneous input,
weight, bias and scale perturbations. Its derivative equals the pairing with
the delivered gradients. Frozen parameters have zero direction. In the grouped
case the proof covers all returned bias gradients before autograd filters them.
The empty expert contributes zero.

For fused accumulation the weight contribution is the new `main_grad` on
overwrite and its change on accumulation. `accumulate` proves that after two
calls both increments appear exactly once, with the old buffer included only
when the first call accumulates. Neither call also returns a weight gradient.

`correctness.py` executes class registration and the compile-support checks of
`ops.basic.BatchedLinear` and `ops.basic.GroupedLinear`. Neither registers a
forward or backward custom op. `batch_dispatch` and `group_dispatch` use the
shared fuser proof to show that any proposed custom result is ignored. There
is no separate fake implementation to compare. For eager metadata the script
traces 640 forward/backward pairs, including the Python allocation code for
grouped bias and scale reductions. The checks cover saved tensors, outputs,
input and parameter gradients, extra gradient slots, grouped versus discrete
storage and the accumulation marker.

The traces use dense BF16 tensors on one CUDA device, FP32 scales and scale
gradients, groups of 128, 0 and 256 rows, widths 128 and 256, and three batch
entries with intervening dimensions [], [5] or [5, 7]. Dense strides follow
from the allocation, slicing and view contracts. Packed layouts describe
logical rowwise data. The result assumes the [local training scope](README.md),
including uniform trainability in a group, and a single op without fusion
rewrites. It does not establish FakeTensor support inside native children,
compiler scheduling, aliasing, or numerical error bounds.

## Public admission and recipe selection

`GroupedOps:Admission` runs both constructors with symbolic integer dimensions,
meta allocation and a stub base class. It checks 64 concrete grouped parameter
and hook configurations separately. The admission proofs assume integer
dimensions, canonicalized types, default environment settings and prepared
parameters. For BatchedLinear the checks include batch axis, CUDA placement,
row count, high-precision input, backward override and the MXFP8 divisibility
constraints. For GroupedLinear they include split alignment, count, availability
of a fused gradient buffer and rejection of unsupported packed parameters.
The routing check uses three groups, testing matching and mismatched counts.

`native_iff` characterizes the grouped-tensor path selector for arbitrary
modeled capabilities, cuBLASLt versions and alignments. It covers plain, custom,
delayed, current, block-scaled FP8, MXFP8 and NVFP4 recipes, including the NVFP4
RHT and row-scaling checks. The recipe predicates and hardware queries are
inputs. Compute capability is encoded as ten times major plus minor with a
single minor digit. Hardware properties are assumed stable per device. The
extractor bypasses the LRU cache to check its underlying predicate. Dispatch
admission does not establish support inside a selected kernel or include every
initialization and parameter materialization check. Neither op implements TP/SP.

## Joint training contract

`GroupedOps.Complete.layer` in `GroupedOps:Admission` puts both projections
on the intersection of the admission, value and metadata domains. One call
chooses the batch axis or expert routing, dimensions, parameter packing,
bias and scaling, trainability, saved inputs and accumulation mode. Lean
proves that the constructor and route pass, dispatch returns the expected
metadata, each of the three results equals its mathematical reference,
and each input gradient has the correct row count. The derivative of the
sum of the three losses pairs with the delivered gradients including fused
writes. This uses the dense BF16 metadata profiles above, high-precision
training with the plain recipe, immediate wgrad, group split alignment one,
and exact-real products under the child contract. Matrix entries, gradients
and directions are arbitrary subject to the frozen-parameter restrictions.
`inhabited` checks concrete batch, packed and split examples.
`child_exists` constructs a GEMM and reduction model satisfying the contract.
The more general sizes in the admission proof and the quantized products
below remain separate results.

## Deferred weight gradients

`GroupedOps:Delayed` extends the unquantized training checks with 256 executions
of GroupedLinear, the checkout's WeightGradStore and `backward_dw`. `enqueue`
leaves the physical buffers untouched while returning non-weight results.
`pop` checks the single queued job, hook count and normalized result, including
an existing ordinary gradient. A second pop on the empty queue is idle.
`delayed_derivative` uses that result in the real derivative. `microbatches`
proves the total over arbitrary lists of completed per-expert writes, including
fused BatchedLinear, with optional first overwrite and subsequent additions.

`captured_dispatch` connects each queued write to the source trace. The
extractor also enqueues three distinct callbacks and checks FIFO order.
`Runs` models any interleaving of enqueue and nonempty pop for one fused
weight. `conservation` counts pending jobs and hooks and proves that draining
the current queue yields the same value as completing all writes in order.
`run_exists` constructs a complete schedule. With a first overwrite followed
by additions, `flushed` identifies the final value and `run_derivative`
uses it in the directional derivative of the sum of microbatch losses.
`rounding` bounds per-entry error by the sum of supplied local error bounds.
This assumes FIFO execution, retained operands and overwrite flags, one hook
per job preserving the buffer and no interfering writes.

## Batched quantization

`GroupedOps:Quantized` runs 256 BatchedLinear profiles through the Python
strided GEMM wrapper. Both batch axes use 32 rows per GEMM. The MXFP8 path
checks the compact rowwise and columnwise operands and the special two-dimensional
view when the batch axis is second to last. The fallback dequantizes rowwise
operands. `quantized_correct` characterizes the products, bias reduction and
gradient writes in terms of arbitrary effective quantizations. `replay_iff`
proves exactly when saving the original input and requantizing it leaves the
result unchanged. These profiles start with high-precision weights, assume
correct native GEMM layout interpretation and make no derivative claim for
quantization.

## Quantized experts

`GroupedOps:Experts` checks 320 training profiles through the two GroupedLinear
paths. It executes the homogeneous split-quantization wrapper, packed and
discrete parameters, current and MXFP8 quantizer interfaces, prequantized MXFP8
inputs or gradients with packed weights, fused bias reduction and the separate
scaled reductions. The native split, packing, requantization and GEMM calls
are contracts. The extractor checks group order, offsets and availability
of each operand orientation. It models one expert at a time, including the
empty expert, with high-precision initial weights and immediate wgrad.

These value traces select the path explicitly. Hardware and recipe
admission are checked separately in `GroupedOps:Admission`. The grouped
MXFP8 traces declare split alignment 128. The current scaling traces
use alignment one as on Blackwell. The extractor checks the alignment
passed to the offset builder against the splits 128, 0 and 256.

`products` characterizes all returned results and the main-gradient buffer
using independent effective operands for forward, dgrad and wgrad.
`dispatch` equates the two paths when those effective operands agree.
`bias_from_original` proves that bias and scale reductions use the incoming
gradient before local quantization. For prequantized inputs and gradients
the starting values denote their dequantized contents. Quantizer state,
cross-expert scaling, numerical error and differentiation through quantization
remain outside these identities.

## Two independently configured weights

`GroupedOps:Mixed` runs the checkout's Sequential grouping, fuser plan
selection and GroupedLinear first-use guard for two discrete weights.
A fresh fuser rejects mismatched trainability. An initial no-grad call
with both weights trainable followed by reuse of the fuser with the
same recipe skips the guard. The check assumes a single op, no fusion
rewrite, initialized parameters and the same active recipe.

The extractor also runs 128 configurations through grouped forward,
backward and, where requested, `backward_dw`. The two 1×1 experts each
receive one row, without bias or quantization. It varies both experts'
trainability and overwrite flags, the grouped versus split path, delay
and fusion. It records the second weight's returned autograd slot,
explicit gradient and main buffer separately. Ordinary gradients start
empty. The old value belongs to the main buffer only. The extractor
rejects simultaneous returned and explicitly written ordinary gradients.
Ordinary autograd is
assumed to drop returned slots for frozen weights. Explicit writes
bypass this filtering.

`compatible_iff` characterizes agreement with per-weight semantics for
every integer old buffer and update. The second trainable weight needs
the first to be trainable. For deferred or fused writes, the converse
must also hold. When fused updates are required, both overwrite flags
must agree. This is a guarantee for all values. With a zero old buffer,
overwrite and accumulation can agree even when their flags differ.
`correct` proves sufficiency for any additive value type.
`fresh_iff` isolates the overwrite condition even on fresh calls. The
condition concerns separately registered weights and assumes a main
buffer per fused weight. A packed weight has one shared flag.

The source traces have exactly two experts. For any positive expert count,
`list_iff` lifts the result to the complete output list under a pointwise
assumption. Every expert must follow the extracted first-weight decision
with its own old value and update. This excludes interference between
buffers. Then a trainable expert implies the first is trainable, explicit
writes require uniform trainability, and fused writes to trainable weights
require uniform overwrite flags.

The following CUDA reproducer uses the public op. With both weights
trainable and `replace=(False,True)`, the second buffer becomes 2,
although overwriting it should produce 1. After warming up a Sequential
and setting `train=(False,True)`, the second ordinary gradient is absent
instead of 1. With `train=(True,False)`, immediate autograd correctly
leaves the second gradient absent, but deferred backward writes 1 and
fused accumulation changes the frozen buffer from 1 to 2. A fresh call
with unequal trainability raises in `pre_first_fuser_forward`. Equal flags
on both weights gave the expected results. These observations used BF16
on RTX 5880 Ada, PyTorch 2.16.0a0 (26.12), checkout Python and the installed
extension. Only the split path was exercised on GPU.

```python
import torch
import transformer_engine.pytorch as te

def run(train, replace=(False,False), warm=False, delay=False, fuse=False):
    op = te.ops.GroupedLinear(2, 1, 1, bias=False, dtype=torch.bfloat16, device="cuda",
                              delay_wgrad_compute=delay, accumulate_into_main_grad=fuse)
    model = te.ops.Sequential(op) if warm else op
    x = torch.ones(2, 1, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    splits = torch.tensor([1, 1], device="cuda")
    weights = (op.weight0, op.weight1)
    if fuse:
        for w in weights:
            w.main_grad = torch.ones_like(w)
    if warm:
        with torch.no_grad():
            model(x.detach(), splits)
    for w, flag, reset in zip(weights, train, replace):
        w.requires_grad_(flag)
        w.overwrite_main_grad = reset
    model(x, splits).sum().backward()
    if delay:
        op.backward_dw()
    values = [w.main_grad if fuse else w.grad for w in weights]
    return [None if g is None else g.item() for g in values]

print(run((True, True), (False, True), fuse=True))
print(run((False, True), warm=True))
print(run((True, False), warm=True, delay=True))
print(run((True, False), warm=True, fuse=True))
print(run((True, True), (True, True), fuse=True))
```

## Deferred quantized experts

`GroupedOps:Postponed` reruns the 320 quantized expert profiles with a
deferred weight GEMM, both with and without a prior ordinary gradient.
`saved` identifies the recorded queue, hook counts and physical writes with
the deferred trace on the effective columnwise operands. `normalized` shows
that after one pop the delivered increment agrees with immediate execution,
including the bias and scaling results. `products` transfers that equality
to the independent effective product specification. `accumulation` proves
the fused result after a first overwrite followed by additions for any
nonempty list of completed jobs, each with its own effective quantizers.
This assumes stable captured operands, including the backing storage,
pointers and inverse scales until dequeue, and uniform flags as in the
original deferred and quantized checks.
