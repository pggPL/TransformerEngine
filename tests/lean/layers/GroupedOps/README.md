<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fusible BatchedLinear and GroupedLinear

`extract.py` executes the checkout's PyTorch `ops.basic` methods with symbolic
BF16 buffers from the [GroupedLinear checks](../Grouped). It checks 384
`BatchedLinear.op_forward` / `op_backward` calls across ranks 2–4, both batch
axes, saving original or effective inputs, bias and trainability flags.
128 `GroupedLinear.fuser_forward` / `fuser_backward` calls cover both dispatch
paths, packed and discrete parameters where supported and per-token bias
scales. Each grouped run uses splits of 128, 0 and 256 rows. It checks all
three slices against one per-expert expression after renaming their symbols.

`batched_correct` and `grouped_correct` transfer the GEMM and reduction
contracts to the output, input gradient, parameter gradients, scale gradient
and resulting `main_grad` for one batch member or expert. The checks include
overwrite and accumulation. `grouped_paths_agree` relates the fused and
separate scaled-bias computations. `grouped_batched_agree` compares a group
and a batch entry with the same rows, unscaled bias and matching gradient
requests. The grouped result describes the gradients returned by the
operation, before autograd filters frozen parameters.

Lean uses arbitrary row types and lists with exact operations. Interpretation
assumes compatible rows, gradients and scales, correct split and view
semantics, faithful extraction, and the specified sublayer contracts.
These are prepared local training calls with input gradients, uniform grouped
trainability, no quantization, no delayed gradients and no offloading.
Construction, hardware selection, fuser scheduling, floating-point rounding,
distributed wrappers and native execution are outside the proof.
