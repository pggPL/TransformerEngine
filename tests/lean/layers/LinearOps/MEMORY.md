<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# BasicLinear and ops.Linear memory

[The memory proof](LinearOpsMemory.lean) counts live storage in bytes for local BF16
tensors. For an `m × k` input and `n × k` weight use `x = 2mk`, `w = 2nk`,
`y = 2mn` and `bias = 2n`. The caller keeps its input, parameters, optional
BF16 `main_grad`, output and incoming gradient alive. `other` includes any
additional persistent buffers. Entry storage is `other + x + w` plus the actual
bias and main buffers. A detached view of the main buffer costs zero extra bytes.

[memory.py](memory.py) executes both constructors and the fuser for all 2,048
Boolean assignments in [extract.py](extract.py). It traces quantization, GEMM
destinations, the separate bias operation, saved tensors, dequantization and bias
reduction. Each observed stage must give the same steps on every path assigned
its name. Lean proves the two peaks, end storage and validity for every composition
of these stages, including combinations beyond the Python domain.

- **Forward.** The extra peak for dense GEMM is `y + fwd`. For FP8 it is
  `qx + max(packX, qw + max(packW, y + fwd))`. With a separate bias add, also
  take the maximum with `saved + 2y + addBias`. A fused epilogue needs no second
  output. End storage adds `y + saved`. The saved originals alias entry storage.
  FP8 saves no new storage with high-precision override or inactive linear
  backward, `qw` for input gradient alone and `qx + qw` for weight gradient.
- **Backward.** Add a fresh `y` for the incoming gradient if any input, weight or
  bias needs a gradient. `Plan.backwardHigh` takes the maximum of the bias and
  gradient preparation, restored operands, and gradient GEMMs, carrying the live
  bytes from preceding stages. Dequantized override restores the saved operands.
  For both GEMMs the extra peak at their start is
  `x + max(dgrad, wgrad + freshWeight)`, with `freshWeight = 0` for writes to
  `main_grad` and `w` otherwise. Weight-only training also computes dgrad.
  A bias in an active suffix computes its gradient even if frozen.
- **Exit.** Release saved FP8 payloads, quantized incoming gradient, restored
  operands and unrequested gradients. `Plan.returned` counts fresh weight
  storage, requested dgrad and requested bias gradient. A gradient aliasing
  `main_grad` on overwrite adds no storage. Autograd accumulation into leaf
  buffers is outside this boundary.

The native contracts supply private scratch at each call and effective unique
FP8 sizes `qx`, `qw`, `qg`, including private metadata. The model assumes stable
single-layout Float8CurrentScaling storage with non-TN support, faithful saves,
no copies on reshape, and release of unsaved forward payloads before a separate
bias add. Backward retains temporaries through the GEMMs. It excludes distributed
modes, compilation, allocator reservation, concurrent streams, CPU offload and
fusion passes beyond the optional forward bias epilogue.
