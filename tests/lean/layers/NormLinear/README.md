<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNormLinear

The extractor runs public eager forward, the autograd wrappers, context save
and restore, normalization dispatch, gradient preprocessing and the GEMM
wrapper on symbolic 2D BF16 operands. It covers LayerNorm and RMSNorm,
zero-centered gamma, both RMSNorm residual paths, optional returned input
and norm output, applied or returned bias, and input, weight and bias
gradient requests. The 1,024 assignments include redundant flags such as
returning an absent bias, which the prepared module disables.

`correct_iff` characterizes when all outputs and delivered gradients agree
with the reference. It assumes `Joint.TexContracts` for real-valued GEMMs
and reduction, and `FusedContract` for adding the returned-input gradient
inside RMSNorm backward. The norm output gradient enters **before** norm
backward and the input gradient enters **after** it. Given the directional
derivative contract for normalization alone, `derivative` proves that pairing
the delivered gradients with any direction that freezes unrequested
parameters gives the derivative of the extracted outputs paired with their
incoming gradients.

The check assumes trainable norm parameters, faithful Python extraction,
saved tensors and autograd routing, compatible nonempty shapes, an
unsplit local weight and ordinary gradient writes. It excludes numerical
rounding, quantization, distributed execution, compilation, debug mode,
offloading and delayed or fused weight updates.

## Known counterexample

With a frozen weight and a trainable applied bias, `frozen_weight` proves
that Python drops the bias gradient. Plain gradient preprocessing leaves
the reduction to the weight GEMM, which the frozen weight skips.

```python
import torch
import transformer_engine.pytorch as te

m = te.LayerNormLinear(16, 16, device="cuda", params_dtype=torch.bfloat16)
with torch.no_grad():
    m.weight.zero_()
    m.bias.zero_()
m.weight.requires_grad_(False)
x = torch.zeros(1, 16, device="cuda", dtype=torch.bfloat16)
m(x).sum().backward()
print(m.bias.grad)
```

The expected result is sixteen ones. On an RTX 5880 Ada, the result was
`None` with both LayerNorm and RMSNorm. Leaving the weight trainable gave
sixteen ones in both controls.

When this regression is fixed, remove `missingBias` and `frozen_weight`,
drop the guard from `values_correct` and `derivative`, and replace
`correct_iff` with an unconditional check. Keep the reference and the
frozen-weight assignments unchanged.
