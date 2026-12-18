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
