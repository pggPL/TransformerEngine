<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Memory of fusible BatchedLinear and GroupedLinear

`memory.py` observes allocation, save, reduction and GEMM order on the
[local training traces](README.md). `allocations` checks the resulting
decisions for both batch axes, the legacy grouped path and graph-safe paths
with packed or discrete parameters. Python checks the sampled shapes and
three groups including an empty middle expert. The Lean byte formulas apply
to other sizes under the same allocation pattern.

`linear_memory` proves validity, both phase peaks and both exits. Sizes are
in bytes. For G groups, R total rows and K input and M output features, the
BF16 input, weight, bias and output cost 2RK, 2GMK, 2GM and 2RM. Entry counts
distinct inputs, parameters, an existing BF16 main gradient when configured,
int64 grouped splits, optional FP32 scales and caller-owned ambient storage.
Splits, reshapes, saved inputs and weights are aliases. Backward starts from
the forward exit plus one fresh output gradient. Input, output, parameters
and the incoming gradient remain live throughout backward.

- `forwardExtra` compares metadata construction, GEMM with any temporary
  stacked bias, and a final bias operation. Batched bias needs a second
  output. Legacy scaled bias uses an FP32 product for one expert at a time.
  Graph-safe offsets share one retained allocation, including 16-byte
  alignment and the extra alignment allowance from `bulk_allocate`.
- `backwardExtra` compares the temporary cumulative sum, grouped reduction,
  input and weight GEMMs, and batched bias reduction. Grouped FP32 bias
  gradients overlap the returned BF16 casts. The optional gradient of the
  scales stays FP32. Legacy grouped GEMM allocates fresh weight gradients
  before the input gradient. The graph-safe and batched paths allocate them
  afterwards. The final live set releases offset metadata and local buffers.
- `main_grad` bounds the reduction in additional backward peak from reusing
  a weight gradient buffer by its byte size for the same scratch budget.
  The existing buffer also raises entry storage.

The contract assumes contiguous BF16 tensors, device-local int64 split sizes,
fresh outputs, no FP8, no delayed or distributed gradients, and no offloading.
`Scratch` supplies operation-local workspace including any hidden allocations
beyond the explicit results. Python locals live until reassignment or return.
Native kernels, allocator rounding, autograd accumulation and fuser scheduling
outside the checked methods are outside the model.
