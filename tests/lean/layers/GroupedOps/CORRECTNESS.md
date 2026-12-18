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

`products` characterizes all returned results and the main-gradient buffer
using independent effective operands for forward, dgrad and wgrad.
`dispatch` equates the two paths when those effective operands agree.
`bias_from_original` proves that bias and scale reductions use the incoming
gradient before local quantization. For prequantized inputs and gradients
the starting values denote their dequantized contents. Quantizer state,
cross-expert scaling, numerical error and differentiation through quantization
remain outside these identities.
