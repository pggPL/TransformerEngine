<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Softmax registrations and output strides

[softmax.py](softmax.py) runs the checkout's eight `te_softmax` registrations,
including the four forward operators' context setup and autograd callbacks.
[Softmax.calls](Softmax.lean) checks the selected operation, saved output,
scale, mask and use of the native overwrite path. The extractor also checks
that only the input tensor receives a gradient. `adjoint` assumes the two
native backward variants implement the same adjoint at fixed mask and scale.
The 32 Boolean assignments per variant vary overwrite permission, compilation,
grad mode and whether the incoming gradient and saved output are base tensors.
The flags describe the helper boundary after hook checks by the caller.

For FP16/BF16 inputs with legal sizes assume the native allocation contracts
of `pytorch/csrc/extensions/softmax.cpp`. Forward returns the input shape,
dtype and device with standard contiguous strides. Backward returns the
incoming gradient geometry with standard contiguous strides. The triangular
variant needs square matrices. The geometry claim ignores ownership and
version counters. `agreement_iff` assumes a dense non-overlapping input for
which PyTorch's default `empty_like` preserves strides. All fake backward
allocations explicitly request contiguous format. Forward metadata agrees
exactly when the input has standard contiguous strides.

## Reproducer for the masked operator

The `transposed` theorem has a concrete witness. With TE imported and its
operators registered, run the following on CUDA.

```python
import torch
import transformer_engine.pytorch
from torch._subclasses.fake_tensor import FakeTensorMode

x = torch.randn(2, 4, 64, 32, dtype=torch.bfloat16, device="cuda").transpose(2, 3)
m = torch.zeros(2, 1, 32, 64, dtype=torch.bool, device="cuda")
op = torch.ops.te_softmax.scaled_masked_softmax_fwd
out = op(x, m, 1.0, False)
with FakeTensorMode() as mode:
    fake = op(mode.from_tensor(x), mode.from_tensor(m), 1.0, False)
print(out.stride(), fake.stride())
```

On RTX 5880 Ada this printed `(8192, 2048, 64, 1)` and
`(8192, 2048, 1, 32)`. The same difference occurred through
`FusedScaleMaskSoftmax` with an arbitrary mask. Both agreed for
`x.contiguous()`. In a cross-attention control with BSHD layout, four heads,
dimension 64 and the unfused backend, `DotProductAttention` passed contiguous
scores from `baddbmm` and `view`. This example establishes a difference at
the softmax boundary. It does not show a failure of that public DPA call.
