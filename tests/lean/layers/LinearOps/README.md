<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# BasicLinear and ops.Linear

The extractor runs both constructors and `OperationFuser` on symbolic 2D
BF16 tensors, including backward selection, saved tensors, the optional
`ForwardLinearBiasActivation` fusion, `Bias`, and the GEMM wrapper. It
varies gradient requests, bias, fusion, `main_grad` writes, plain or
Float8CurrentScaling operands, and both backward overrides. The 2,048
flag assignments include redundant combinations.

Under `Joint.TexContracts`, `values` gives the outputs, requested gradients,
write destination, marker and activation of backward. `main_write` checks
the immediate GEMM write for arbitrary old contents. For an initially zero
buffer, `derivative` relates the unquantized backward to the directional
derivative of the extracted forward with frozen directions excluded.

The model assumes faithful extraction and saved tensors, abstract module
registration, a local dense weight, compatible nonempty shapes and
deterministic effective quantizers. It stubs initialization and recipe
hooks. It excludes other fusion passes, distributed modes, compilation,
offload, quantized parameter storage and rounding.

## Conditional overwrite counterexample

Both classes require a caller-supplied `main_grad` and give no guarantee
about ordinary `.grad`. Neither requires clearing `.grad` between calls.
`BasicLinear` documents that `overwrite_main_grad=True` selects a
replacement write. The stronger convention in
[`MegatronTrainingHelper`](../../../pytorch/utils.py) requires a set
`grad_added_to_main_grad` marker and no ordinary weight gradient after
a fused write. `protocol_iff` isolates the failure of this convention
to a trainable weight with both main-gradient writing and overwrite enabled.

```python
import torch
import transformer_engine.pytorch.ops as ops

m = ops.BasicLinear(16, 16, device="cuda", dtype=torch.bfloat16, accumulate_into_main_grad=True)
w = m.weight
with torch.no_grad():
    w.zero_()
w.main_grad = torch.full_like(w, 3)
w.overwrite_main_grad = True
w.grad_added_to_main_grad = False
x = torch.ones(1, 16, device="cuda", dtype=torch.bfloat16)
for _ in range(2):
    m(x).sum().backward()
    print(w.main_grad[0, 0].item(), w.grad_added_to_main_grad)
```

On an RTX 5880 Ada, both `BasicLinear` and `ops.Linear` produced 1 then 2
instead of 1 then 1. The marker remained false. The detached GEMM output
returned to autograd shares storage with `main_grad`. If autograd retains
that storage as `.grad`, the next in-place gradient accumulation adds the
new value to itself after the overwrite. `repeated_overwrite` proves this
under that explicit aliasing assumption for a nonzero second gradient.
It does not prove which buffers PyTorch retains.

Setting `w.grad = None` between calls or using FP32 `main_grad` prevented
the double write in both tests. With overwrite disabled, accumulation
gave 4 then 5, set the marker and left `.grad` absent. After a fix,
check `values` against the unmodified reference on every branch and
replace the counterexample with an unconditional overwrite theorem.
