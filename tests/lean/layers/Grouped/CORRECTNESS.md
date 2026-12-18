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
