<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Delta attention memory

`memory.py` observes 5,136 local calls through the same four Python adapters
as the [value proof](README.md). `layout_copies` checks the identities of
copied arguments, output copy, checkpoint dispatch and state return. It uses
contiguous inputs with nondegenerate dense batch and sequence axes. THD,
BSHD and GDP's extra Householder reshape are views. For SBHD every packed
argument is copied and restoring the transposed output needs another buffer.

`attention_memory` proves schedule validity, both peaks and both exit sizes.
`entry` counts ambient storage, distinct input tensors and one supplied or
already cached int32 offset array. Q/K/V are BF16. Decay gates are FP32.
GDN, GDP and KDA use FP32 beta, GDN2 uses BF16 beta and write gate.
Initial and final states, amplitude and gate bias are FP32 when present.
All tensor inputs except offsets receive matching gradients.

Write P for packed copies, O for the result including any final state, C for
the SBHD output copy, G for input gradients and S for extra native saved
storage. Training, no-grad and backward scratch peaks are T, N and W.
The table gives **additional live bytes above each phase's entry**.

| Path | Forward peak | Forward retained beyond O | Backward peak |
| --- | --- | --- | --- |
| Direct | O + P + S + max(T,C) | P + S | G + W + C |
| Reentrant checkpoint | O + max(P+N,C) | 0 | O + P + S + max(T,G+W+C) |

Backward starts with the entire forward exit plus fresh cotangents of size
O. It ends with the original entry, both O buffers and G. Checkpoint inputs
alias the originals. The initial no-grad call releases its packed inputs
before output restoration. Replay keeps its returned tensors through backward.

This contract assumes the training kernel saves the packed inputs and S,
without retaining an extra reference to the pre-restoration output. Native
scratch overlaps its results. SBHD backward stages one contiguous output
cotangent and produces gradients whose layout can be restored by views.
The model excludes CP, allocator rounding, RNG bookkeeping, lazy offset
creation, gradient accumulation outside the adapter and hidden workspaces
beyond the supplied native costs.

`checkpoint_tradeoff` compares both schedules with identical inputs and native
costs. If no-grad workspace is at most training workspace, checkpointing cannot
raise the forward peak. It removes P + S retained bytes. With the original
output still live and replay returning fresh outputs, its absolute backward
peak is at least O bytes higher.
