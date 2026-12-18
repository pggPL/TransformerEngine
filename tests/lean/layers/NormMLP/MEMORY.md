<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNormMLP storage

`memory.py` executes the same eager public layer and autograd helpers as the
value extractor. It observes native calls, returned identities, context saves,
checkpoint replay, explicit clears and the optional residual gradient add.
The 288 training traces cover LayerNorm and RMSNorm, three bias modes, an
optional second output, checkpointing and the twelve activations. GELU uses
the JIT bias-GELU path (`fusion`), including its no-bias branch. GEMM-GELU,
frozen parameters, FP8, compilation, parallelism, offload, accumulation and
delayed gradients are outside this model.

## Byte formulas

`Shape.costs` uses dense BF16 parameters, activations and gradients, with FP32
normalization statistics. For T tokens, width K and FFN width H, let N be
2H for gated activations and H otherwise. Then X = 2TK, Z = 2TN, V = 2TH
and S = 4T for RMSNorm or 8T for LayerNorm. The input, parameters and unrelated
resident storage are already live at entry. Returned FC2 bias aliases a parameter.

* Forward retains X for the main output and another X if normalization is
  returned. Extra saved storage is zero with checkpointing. Otherwise it is
  S + Z + V plus X only if that normalization is private.
* `fwdPeak` takes the maximum of the live sets at normalization, FC1, activation
  and FC2, each including its own scratch. Before FC2 the checkpoint path
  clears Z except with bias-GELU, where the pre-bias tensor survives FC2.
* Backward starts with the forward end plus distinct contiguous output
  gradients. A returned bias gradient passes through by identity. Replay
  reconstructs the normalized input, statistics, FC1 and activation, skipping
  FC2. If the original normalized output was returned, replay needs another X.
  `bwdExtra` is the peak increase above this backward entry. The FC2 input
  gradient lives until the Python frame returns. The JIT path allocates the
  FC1 bias gradient during activation backward, other paths during FC1 wgrad.

`forward_exact` and `backward_exact` check peak, final live bytes and valid
releases. `memory` combines them and checks that delivered input and parameter
gradient bytes include the returned bias exactly once.

The model pins external inputs, outputs and incoming gradients through
backward. Clearing the internal handle for a returned norm leaves the
caller's storage live. Private clears reclaim storage immediately, aliases
share storage and the native operation peaks include all kernel workspaces
and JIT intermediates in their supplied scratch costs. The model excludes
RNG snapshots, allocator pooling, stream delays and framework bookkeeping.
It describes logical byte counts under those contracts.
