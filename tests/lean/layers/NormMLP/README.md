<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNormMLP

The extractor runs the checkout's public `LayerNormMLP.forward`, eager autograd
entry points, context setup, saved tensor restoration, checkpoint replay,
normalization dispatch, JIT wrappers, activation lookup, gradient preprocessing
and GEMM wrapper. It records symbolic operands at the native and fused JIT
boundaries. It checks all 2,496 combinations of LayerNorm or RMSNorm, centered
gamma, checkpointing, 12 activations (two fusion choices for GELU), three bias
modes, optional returned normalization and independent FC weight trainability.
The extractor checks that changing the activation name, centering or
checkpointing preserves the trace after substituting the corresponding flags.

`observed` compares the output, optional returns and all seven input and
parameter gradients with `reference`. Both projections use `Joint.TexContracts`.
Normalization and activation are arbitrary pure functions with corresponding
backward operations. Extraction assumes the fused GEMM and JIT paths implement
the indicated combinations of bias, GELU, its pullback and token reduction.

Outside the counterexample, `derivative` proves that the dot product of the
delivered gradients with a direction equals the directional derivative of
the public outputs paired with incoming gradients. Frozen weights have zero
directions. The proof uses local tangent and adjoint contracts for normalization
and activation at the chosen inputs. These require differentiability there.

The model covers a preconfigured single-rank training module with 2-D symbolic
BF16 tensors, trainable input, norm parameters and present biases. It trusts
Python extraction, symbolic shape bindings, deterministic replay, autograd
storage, returned-bias identity gradients and value-preserving casts.
It excludes constructor checks, nondefault activation parameters, FP8, debug,
compilation, distributed operations, offloading, delayed or accumulated weight
gradients, memory lifetime and rounding.

## Known counterexample

`correct_iff` and `frozen_fc2` isolate a defect. With an applied FC2 bias and
frozen FC2 weight, `grad_output_preprocess` leaves bias reduction to the weight
GEMM. The weight guard skips it. The gradient should be `some (db a.g)`.
After the fix in #4125, keep the reference and frozen-weight configurations
unchanged. Regenerate the trace, remove `missing` and the guard on `derivative`,
then replace `observed`, `correct_iff` and `frozen_fc2` with unconditional equality.

```python
import torch
import transformer_engine.pytorch as te

block = te.LayerNormMLP(32, 32, activation="relu", bias=True, params_dtype=torch.bfloat16)
with torch.no_grad():
    for param in block.parameters():
        param.zero_()
block.fc2_weight.requires_grad_(False)
x = torch.zeros(16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
y = block(x)
y.sum().backward()
print(block.fc2_bias.grad)  # None, expected torch.ones_like(y).sum(0)
```

On an RTX 5880 Ada, the frozen weight gave `None` with and without checkpointing.
With a trainable weight both runs returned 32 entries equal to 16. The check used
TE 3.1.0.dev0, PyTorch 2.16.0a0+cba4a42aa4.nv26.12, CUDA 13.5, driver 595.112.07,
`NVTE_CUDA_ARCHS=89` and `NVTE_TORCH_COMPILE=0`.
