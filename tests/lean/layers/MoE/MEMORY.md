<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# EP fuser storage

[MoEMemory.lean](MoEMemory.lean) gives each operation an independent budget.
All sizes are unique device storage in bytes. `baseline` includes the shared
EP buffer, handle, counts and unrelated live storage. The saved dispatch
and combine states refer to this buffer. Assume no additional device tape,
zero-copy disabled and BF16 EP communication. The received row count includes
padding or reserved output capacity.

- **MoeDispatch** takes BF16 tokens, INT64 indices and FP32 weights. It retains
  BF16 received tokens and FP32 received weights. The count output aliases
  the buffer. Backward allocates source token and routing-weight gradients,
  plus temporary zeros if the received-weight cotangent is missing.
- **MoeCombine** takes expert output and INT64 indices and retains BF16 source
  output. Its backward allocates BF16 expert gradients. No index gradient
  or additional routed-weight storage is produced.

The caller retains inputs, outputs and supplied cotangents. Backward starts
at forward exit plus the new cotangents. For combine input and dispatch
cotangents, a quantized tensor occupies `quantized` bytes including scales.
Conversion materializes BF16 until the EP helper returns. Plain BF16 and
supplied FP32 weights are contiguous. Scratch inputs describe each helper's
excess peak above its inputs and fresh outputs.

[memory.py](memory.py) reuses the value tracer to observe dequantization,
zero creation and EP call order across all eight training profiles. Lean
checks both schedules against the byte formulas in `dispatchBytes` and
`combineBytes`. Buffer validity, physical EP helper allocations and tensor
metadata are assumptions. The figures exclude allocator caching, concurrent
users of the buffer, fused overlap and the intervening expert network.
