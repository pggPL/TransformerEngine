<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# GroupedLinear derivatives and metadata

`GroupedDerivative.layer_derivative` relates the extracted Python output to
the delivered input, weight and bias gradients. It pairs each expert's output
with the matching rows of the incoming gradient and includes the cotangent
of any separately returned bias. The proof specializes
`TELinear.backward_exact` to a single row, inducts over each expert batch
(including empty ones) and sums the directional derivatives over an arbitrary number of experts.

The derivative assumes exact real GEMMs and reductions, zero directions for
unrequested input and weight gradients, no prior ordinary weight gradients
and zero initial main gradients unless the call overwrites them. It covers both routes, saved and reconstructed input,
fused accumulation and delayed writes. `main_grad_sum` proves that one
overwrite followed by additions leaves each fused buffer equal to the sum
of that expert's weight gradients for any nonempty list of microbatches.
Each call drains its own delayed work. The separate [value checks](README.md)
also cover frozen weights and inputs.

There is no standalone fake implementation of this module. The extractor
runs 1,024 Boolean assignments on the actual eager constructor, forward,
backward and drain. It normalizes packing flags to supported layouts and
captures returned biases, restored operands, offsets, gradient slots and
the explicit delayed write. `GroupedMetadata.metadata` compares the trace
to a separate shape, dtype, device and optionality specification.
`fake_real` establishes agreement for two child implementations satisfying
the metadata contracts. The contracts assume contiguous BF16 buffers,
dense logical grouped storage, view-preserving splits and int64 indices.

Metadata uses the first microbatch with empty ordinary gradients. The
extractor calls backward directly and observes ordinary autograd slots
before PyTorch accumulates them. It samples splits [128, 0, 256] and
widths 128 and 256. The resulting Lean functions use a symbolic positive expert count. Generalization assumes the same control flow and slot repetition. This
does not establish FakeTensor dispatch, strides of noncontiguous inputs,
CUDA behavior, quantized execution, floating-point error or interleaved
pending microbatches.

## Admission and independently frozen experts

`GroupedAdmission.valid_iff_python` compares the positive-expert configuration
predicate with the direct constructor and forward rejections read from the AST.
`native_iff` also covers build and runtime versions, compute capability encoded
as ten times the major version plus the minor, dtype class, recipe identity,
backward override and NVFP4 flags. `Scope` additionally requires positive
dimensions and TP size, no plain-precision override and 128-row alignment for
the native block-scaled, MXFP8 and NVFP4 paths. These alignment checks are
external preconditions. Assume valid recipes, integer splits, compatible input
shapes, boolean path selection, initialized quantizers and successful base,
allocation and hardware helpers. This concerns entry to the
kernel path. Separate checks apply to training and draining.

`local_sizes` proves that row and column TP restore the full feature dimensions
and that SP is active exactly when requested with TP greater than one. The
extractor also runs all three local modes with TP sizes 1, 2 and 4 and both
SP flags on two experts. Dispatch and combine perform communication outside
this module. `accepted_plain` connects accepted plain training steps to the
extracted value theorem. `drain_iff` characterizes a later explicit rejection
when a requested native route falls back to split with a deferred trainable
weight and applied bias. The result assumes the plain wgrad epilogue produces
a nonempty bias gradient for positive output width. On the same Ada device as below,
a single 1×1 expert with bias, split [1], native preference and delayed wgrad
raised in `backward_dw()` after the module had already written the weight gradient.

For separate weights the source reads `weight_tensors[0].requires_grad`.
`trainable_iff` characterizes when each requested write matches the actual
delivery. Immediate ordinary autograd ignores a slot for a frozen weight.
Explicit delayed or fused writes bypass this filtering. These tests assume
a backward happens and every fused parameter has a buffer. The extractor runs
both weights' trainability flags independently at two experts. Applying the
same slot rule for more experts assumes uniform iteration.

### Public CUDA reproducer

Run in a PyTorch environment with TE built for CUDA.

```python
import torch
import transformer_engine.pytorch as te
for flags in [(False, True), (True, False), (True, True)]:
    for delay, fuse in [(False, False), (True, False), (False, True), (True, True)]:
        m = te.GroupedLinear(2, 1, 1, bias=False, params_dtype=torch.bfloat16,
                             use_grouped_tensor=False, delay_wgrad_compute=delay,
                             fuse_wgrad_accumulation=fuse)
        weights = (m.weight0, m.weight1)
        for w, flag in zip(weights, flags):
            w.requires_grad_(flag)
            if fuse:
                w.main_grad = torch.zeros_like(w)
        x = torch.ones(2, 1, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        m(x, [1, 1]).sum().backward()
        if delay:
            m.backward_dw()
        gradients = [w.main_grad if fuse else w.grad for w in weights]
        print(flags, delay, fuse, [None if g is None else g.item() for g in gradients])
```

With a unit input and unit output cotangent, each requested weight update is
one. The split path on RTX 5880 Ada, PyTorch 2.16.0a0 (26.12), produced the
following values. The test used the checkout's Python source and the installed
extension. It did not exercise the native grouped path.

| Trainable weights | Direct grad | Delayed grad | Fused main_grad, immediate or delayed |
|---|---|---|---|
| False, True | None, None | None, None | 0, 0 |
| True, False | 1, None | 1, 1 | 1, 1 |
| True, True | 1, 1 | 1, 1 | 1, 1 |

The first row loses a requested update. The second row updates a frozen
weight in the delayed and fused cases. The public module docstring does not
specify a uniform trainability requirement.

## Caller buffers

`valid_buffer` characterizes all 32 combinations of shape, device, dtype,
contiguity and gradient requirements for supplied output storage. Python
also compares values and checks aliasing through the actual forward and
backward for both paths, both input gradient flags and either, both or
neither supplied buffer. The buffer must have the exact number of rows
for the selected path. PyTorch gradient accumulation after backward and
unused trailing storage are outside the comparison.

## Quantized products and workspace reuse

`check_quantized.py` executes the module's quantizer selection, split or
native dispatch, cache update, setup, backward and drain. It loads the real
`quantize_weight` and workspace validation helpers. The native quantizers
supply symbolic functions, including distinct dequantization functions.
`GroupedQuantized.values_correct` proves per-expert forward and backward
expressions against matrix products under the GEMM and reduction contracts.
The unquantized output cotangent feeds the bias reduction. Ordinary backward
uses quantized operands. High precision uses the originals and dequantized
backward uses dequantizations of the forward operands. The proof describes
the selected products. It does not differentiate the quantizer.

The 8,688 training executions compare 1,024 normalized assignments across
Current, Delayed, Block, MXFP8 and NVFP4 quantizer families. Delayed excludes
overrides and saving a required input. Overrides use split. Native grouped
runs use the other four families, with packed or separate weights. High
precision takes precedence on redundant double-override assignments.
The comparison covers both gradient requests, bias on/off, original input
retention, microbatch markers and cache presence with or without columns.
For a first marked microbatch with trainable weights it also checks fused
and delayed writes. Three bias reductions are identified under their common
sum contract. All three experts must yield the same indexed expression.

`refresh_then_reuse` checks the next call after a refresh with unchanged
parameters. `columns` and `replay_ready` check when a no-grad checkpoint
forward requests columns needed for a subsequent training forward. The 400
no-grad traces cover recompute and replay flags. Assume stable quantizer
identity and scales, deterministic reconstruction, no primary quantized
weights and no graph skip-update flag. The discrete per-tensor workspace
profiles require a transpose when requesting columns. Inputs, gradients
and weights have the BF16 trace geometry above. Expert zero controls the
request flags. The checks exclude full checkpoint machinery, stochastic
rounding, custom factories, distributed weights and native packing.

## Several outstanding weight gradients

`minibatch_derivative` pairs the final fused weight buffers with a direction
and proves the directional derivative of the sum of all expert losses across
the minibatch. It starts with one overwrite and accumulates the remaining
products. `GroupedQueue.deferred_derivative` proves the same result for a
queue of outstanding updates. `schedule` handles arbitrary interleavings
of submissions and drains, and `flush` counts one hook dispatch per consumed
job and proves that the final queue is empty.

The extractor executes three backwards on a shared module, then four drains.
It observes the overwrite/add operation for each expert, checks FIFO order
and verifies that enqueueing and the final empty drain preserve the buffers.
The 48 sequences vary storage layout, fusion, bias, first marker and overwrite.
They assume compatible prior gradients, a successful drain, a stable mapping
of each parameter to its buffer, uniform trainability and hooks without
side effects. The list semantics for arbitrary pending jobs assume the same
FIFO operations. The induction does not require the Python queue to have
a fixed length.

## Retained quantized metadata

`GroupedRetention.metadata` covers the logical BF16 results, input and
parameter gradients, saved inputs and weights, original weights, bias slots,
first-call cache and delayed ordinary writes. It checks quantizer role, family,
grouping, dimensions and requested row and column directions for retained
quantized operands. The extractor runs 8,384 forwards and backwards across
2,048 normalized assignments with the recipe and override restrictions above.
It uses packed weights and biases together or separate parameters, a cold
workspace and a first or absent marker. The marker is first whenever caching
is enabled. `fake_real` composes child contracts for this trace. The contracts
use the same family per expert and model logical storage. Actual quantizer
buffer formats, alignment of inner tensors and the native backward dispatch
remain outside that result.

## Two calls on one module

`GroupedReplay.two_calls` covers 3,200 pairs of forwards on the same module
with a cold cache, followed by backward for the second output. The first call
runs without gradients. The second runs with both recompute-phase and graph
capture controls. The harness relabels the entries cached by the first call
before tracing the second so a read remains distinguishable from a rebuild.
It records the indicator that the backward context treats the microbatch as
first, both forwards, both caches and both gradients. `replay_equivalent`
proves the second output equals the first and that the second output, gradients
and final cache agree with a fresh build under stable quantization.

The two-call test uses separate or packed weights, no bias, trainable weights
and direct backward. It interprets non-null device flags by their boolean
values under the native no-op contract. The first call receives no graph
skip flag. The second call exercises the field with and without graph capture.
This verifies Python decisions under the modeled state. It does not execute
CUDA graph recording, checkpoint machinery or RNG restoration.

## Combined training statements

`GroupedRun.plain` and `GroupedRun.quantized` use the same local input,
parameters and cotangents, with dimensions determined by the public TP mode.
`Training` restricts both to a first marked microbatch with a fresh ordinary
gradient, uniform expert trainability, BF16, enabled gradients, at least one
active input, weight or bias, no debug, offload or calibration, and a route
that can drain. The fallback restriction is conservative for quantized bias.
The splits must be exactly the per-expert row counts. Ordinary training
allows returned bias, independent packing flags, both fusion choices and
both scheduling choices. In that case the result gives the directional
derivative, the delivery rule, the saved-context policy and the correspondence
of output and input-gradient lengths to BF16 descriptors.

Quantized training further requires applied or absent bias, matching packing
of any weights and biases, supported overrides and a cold workspace.
The per-expert conclusions give products for each requested gradient,
a refreshed weight cache and agreement between the retained original input
and the value trace. Quantizers must preserve row counts. Logical fake and
real results agree given the corresponding child contracts in each theorem.
Exact real arithmetic for BF16 operations is an idealization.

`check_run.py` executes the real quantizer safety methods for Current, Block,
MXFP8 and NVFP4, the public constructor and forward, and checks whether
the backward receives the effective save decision. It varies input and
weight gradient requests, the original-input option, NVFP4 input stochastic
rounding, recipe, override and supported grouping. Non-applicable flags are
ignored. Regular NVFP4 disables reconstruction with stochastic rounding.
Delayed scaling rejects a request to reconstruct a required input. High
precision keeps the original and dequantized backward uses saved quantized
data. This check uses direct backward and no bias. The combined quantized
theorem instantiates the storage and product traces with the effective
decision. It treats each quantized operand as a fixed realization for that
call. It does not characterize an RNG distribution or reuse across draws.

## Per-expert rounding bounds

`GroupedRounding.main_grad_error` applies the elementwise argument of
`Rounding.lean` to the extracted grouped-queue write. For each expert and
coordinate, assume error bounds for the computed products and separately
for the additions on the actual accumulator trajectory. The final physical
buffer after draining differs from the exact fused minibatch gradient by at
most the sum of those errors. There is no addition error on the overwrite.
`buffer_eq` allows arbitrary intervening drains, including empty drains,
provided the submissions are one overwrite and then additions in order.
The proof does not assume associativity of rounded addition. Hardware error
bounds and the validity of splitting a fused operation's error into the
two stated bounds remain kernel obligations.

## Calibration without FP8 execution

The public calibration mode with FP8 disabled can pass admission and then
fail after the split GEMM. The module initializes the per-expert input
quantizers to `None` and populates them only when FP8 is enabled. The split
forward tries to call `input_quantizers[i].calibrate` when calibration is
active. `GroupedCalibration.missing_iff` characterizes that missing receiver
for every expert. `public_failure` relates the first missing receiver to
the observed split result. The model assumes positive expert count, separate
parameters, standard quantizer selection, initialized weights, no debug
or offload, valid inputs and successful operations up to calibration.
It uses `.plain` for FP8 execution disabled even when the calibration
metadata uses a delayed scaling recipe. It does not assert that every other
calibration mode succeeds.

The extractor reads the initialization, selection guard and calibration
loop. It runs the public forward with FP8 disabled, both preferences,
both grad modes, calibration on or off, and one or three experts. A smaller
public GPU reproducer on the same Ada setup is below.

```python
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling

for collect in (False, True):
    m = te.GroupedLinear(1, 1, 1, bias=False, use_grouped_tensor=False,
                         params_dtype=torch.bfloat16)
    x = torch.ones((1, 1), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), te.autocast(enabled=False, calibrating=collect, recipe=DelayedScaling()):
        m.weight0.fill_(1)
        print(m(x, [1]).item())
```

The control printed `1.0`. With calibration the same call raised
`AttributeError: 'NoneType' object has no attribute 'calibrate'`.

## GEMM operand directions

`check_dispatch.py` executes both public GEMM wrappers in
`cpp_extensions/gemm.py`. It traces the ordinary native call and all three
grouped tensor bindings. It also executes the prepare and restore helpers
from `quantized_tensor.py`, treating each logical saved tensor and each
index array as a single tensor. The native call contracts validate dimensions,
layout, bias, output mode and accumulation. The grouped binding receives
the workspace selected for its layout. Internal storage flattening, workspace
bytes and kernel implementation remain outside the check.

`GroupedDispatch.plain_refines` relates the 2,048 plain profiles through
these wrappers to the same reference as the original value theorem.
`directional_products` checks the quantized products when rowwise and
columnwise representations can yield different effective matrices. The
ordinary dgrad uses columnwise weights and rowwise output cotangents.
Ordinary wgrad uses columnwise inputs and output cotangents. Override
branches select originals or dequantized forward data. Each split direction
comes from the wrapper's unwrap call. The grouped binding interprets
transpose flags under its stated kernel convention.

The 984 quantized calls cover 64 normalized assignments at the first marked
microbatch with an empty workspace. They vary both input and weight gradient
requests, applied bias, original-input policy and the two overrides. With
trainable weights they vary delayed computation and fusion. The tested
families and layouts are those of the product check above, excluding
row-scaled NVFP4. `same_orientation` proves that when both orientations
of the operands agree, these products coincide with the earlier single
effective matrix model. Use this extra hypothesis when applying
`GroupedRun.quantized` to an implementation with two representations.

## Inference and checkpoint preparation

`GroupedInference.plain_forward` relates the public plain no-grad route
to forward values, returned bias and output descriptors under the admission
and geometry assumptions. The extractor runs 128 configurations through
the same two GEMM wrappers as the direction checks. It exercises both
input and weight trainability flags, optional and returned bias, and both
grouping options. The marker is absent. Calls enter the eager function
with no autograd context.

`no_grad` checks the quantized value and workspace expression for each
expert under the same activation and weight quantizer contracts.
`fresh_iff` characterizes when a marked call's final weight workspace
agrees with recomputation. Reused data must equal the current quantized
weight. `fake_real` checks output metadata, absence of saved backward
tensors, and consistency of the requested column flag with the checkpoint
trace. The 6,400 quantized calls vary cache presence, column availability,
microbatch markers, recompute phase, bias and overrides. They have frozen
weights and no returned bias. These checks do not model calls within
a live graph capture.

## Padded caller buffers

`GroupedTail.sizes_iff` identifies where tight packing is necessary. It uses
the actual row count arguments of all four output validations and assumes
the split contract for BF16, which requires the split sizes to sum to the
row count. Under the native grouped contract the active prefix may be
shorter. A requested input gradient has the same row capacity as the input.

The extractor runs public training calls with three experts, optional
caller buffers, the input gradient enabled or disabled, and zero, one or
29 extra rows. It checks returned aliases and that the native calls receive
the same active segments. `prefixes` proves that forward, dgrad and wgrad
on active rows match the unpadded reference. `trailing_rows` proves the
prefix and suffix properties of both writes assuming the native primitive
replaces only its active rows. The tail has no specified initial value for
an internal allocation. This test assumes discrete BF16 parameters, no
bias, ordinary immediate wgrad and no alias between distinct arguments.

## Comparison with Linear

| Area | GroupedLinear scope |
|---|---|
| Source checks | Direct constructor and forward guards, native eligibility, parameter roles, active gradients, metadata, saved operands, first marker, weight reuse, graph control flags, delayed FIFO writes and ideal derivatives. The Lean results quantify over symbolic experts and row data under the indexed extraction contracts. |
| Outside the API | There is no separate compiled GroupedLinear fake body in this path. The eager entry bypasses Dynamo. Dispatch and combine own communication. The module checks local TP sizes and SP flags. It rejects the overlap options checked here. |
| Counterexamples | Heterogeneous weight trainability, preferred native fallback with a delayed plain bias, and calibration without FP8 execution. The corresponding conditions and observed CUDA examples are above. |
| Additional obligations | The normalized profile grids do not enumerate all admitted public configurations. A universal transfer requires proving source normalization, uniform expert iteration and lifting the sampled shapes. The current child contracts assume native split and grouped GEMMs, reductions, shape-preserving quantizers, restored saves and arithmetic bounds. They omit custom factories, primary quantized parameters, debug, offload, distributed rematerialization, RNG state and device-side alignment enforcement. |
