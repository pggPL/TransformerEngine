<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Linear storage

[LinearMemory.lean](LinearMemory.lean) checks 512 assignments of grad
mode, FP8, input and weight gradient requests, bias presence and
trainability, delay, fused accumulation and `save_original_input`.
[memory_support.py](memory_support.py) calls the checkout's eager public
forward, the autograd wrappers, backward and, when selected, `backward_dw`.
It checks operation order, parameter and input identities, restored save
slots, native call destinations, queue use and delivered gradients.
`routes` compares the extracted decisions to independent predicates.

## Byte formulas

Use `Size` with `rows = m`, `inputs = k`, `outputs = n`. The table gives
unique tensor storage. Use zero for absent buffers.

| Tensor | BF16 | Float8CurrentScaling |
| --- | ---: | ---: |
| Input or input gradient | X = 2mk | QX = mk + 4 |
| Output or its gradient | Y = 2mn | QY = mn + 4 |
| Weight or weight gradient | W = 2nk | QW = nk + 4 |
| Bias or bias gradient | B = 2n | |

The input, public output and ordinary gradients use BF16. The baseline
includes X, W, B if present, an externally supplied FP32 buffer of 4nk
bytes for a trainable fused weight, and `other` bytes of unrelated or
persistent state. Parameter aliases and the original input cost no extra
bytes. The caller retains the original input and public outputs through
the entire step, including the queue drain. In particular `savedInput`
checks an alias and contributes zero new bytes.

The forward peak above baseline is Y plus forward scratch in plain mode.
With FP8 it is QX + max(input quantization scratch, QW +
max(weight quantization scratch, Y + forward scratch)). At return only Y
and private saves remain above baseline. Private saves are zero without
backward or in BF16. Otherwise they are QW plus QX if wgrad needs the
quantized input. `save_original` proves that saving the original instead
moves QX to backward and leaves the delayed queue size unchanged.

[LinearMemorySupport.lean](LinearMemorySupport.lean) defines the common
`Budget` for both projection suites. `memory` proves valid frees, peak and
end storage for forward, backward and delayed execution and the maximum
over the complete step. The three peaks add `forwardExtra`, `backwardExtra`
and `flushExtra` to their respective starting bytes.

- Backward starts with forward end storage plus Y for a dense incoming
  contiguous BF16 gradient when active. Preprocessing allocates QY in FP8 and may reduce
  bias. A saved original may require QX again. Dgrad allocates X only on
  request. Wgrad allocates W unless it writes directly to the existing
  main buffer. Plain wgrad may also produce B, even for a frozen bias.
- The queue retains Y for BF16, or QX + QY for FP8. The BF16 input is
  already counted. Delayed wgrad runs after the main backward releases
  private saves and incoming gradients outside the queue. Its peak adds
  fresh wgrad and bias results plus wgrad scratch to that boundary.
- After draining, only the baseline, public output and delivered ordinary
  gradients remain. No prior ordinary gradients or queued jobs are present.

## Contracts

Each scratch field bounds additional simultaneous bytes inside that
child, with its operands and results already counted. Include hidden
copies, scaling temporaries and any private workspace there. Shared
workspace resident throughout belongs in `other`. The equations are exact
for the modeled schedule. This is conservative if the implementation
releases a temporary bias gradient or a Linear activation earlier.
A runtime upper bound requires those scratch
bounds, successful releases by the modeled boundaries and no overlapping
unmodeled allocations. Assume fresh, disjoint dense tensors except for
tracked aliases, one FP32 inverse scale per FP8 tensor, non-TN support
without a separate transpose, contiguous BF16 incoming gradients,
faithful saved storage and autograd accepting gradient storage without a
copy. Gradients supplied by the caller are released at backward exit
unless retained by the queue.

The profile covers one rank, one local unsplit weight, no casts or workspace cache, no
returned input or bias, no precision override, replay, offload, debug or
compilation. It excludes allocator rounding and reservations, asynchronous
buffer lifetimes, graph retention, hooks, optimizers and allocator state.
