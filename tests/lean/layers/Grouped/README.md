<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# GroupedLinear

`extract.py` executes the checkout's PyTorch `GroupedLinear` constructor,
public forward, custom autograd forward and backward, and `backward_dw()`.
It loads the actual split helper and weight queue. The symbolic buffers
record expression trees for the observed results and parameter writes.
The generated `ExtractedGrouped.lean` contains one conditional expression
per result field.

- `TEGrouped.cut_cat` proves that slicing by cumulative row counts recovers
  every batch in a concatenation of arbitrarily many expert batches, including empty batches.
- `TEGrouped.grouped_correct` proves agreement with independent
  affine maps, their input adjoints, weight outer-product sums and bias
  sums. It checks output order, returned biases, autograd slots, queue
  depth and weight buffers after one drain.
- `TEGrouped.weight_delivery` combines the autograd slots with stored
  gradients and proves the same update for immediate and delayed weights.
  Fused updates respect first-microbatch and overwrite flags.
  `TEGrouped.bias_delivery` includes the cotangent of a separately returned bias.

## Scope

6,144 executions at three experts cover the split and GroupedTensor paths, separate or packed
weights and biases, absent or returned bias, input and weight gradient flags,
gradient delay, fusion, overwrite, previous gradients, first microbatch
(`True`, `False`, `None`) and saving the original input. The extractor checks
that packing and non-first microbatch variants agree after unpacking, leaving
2,048 profiles. It checks returned bias identity, offset strides and that
delayed gradients leave buffers untouched before the drain.

Lean proves the row slicing and deliveries by induction for arbitrary expert
counts and lengths, including empty experts, given matching cotangent lengths.
Python normalizes each observed list to its indexed expression, checking every
expert separately. It also compares 1,152 flag profiles each at 1, 2, 4 and 12
experts with the expressions obtained from splits `[128, 0, 256]`. Input width
is 128 and output width 256. Applying these expressions to other calls assumes
the same control flow and index-independent loop body. Each run uses eager, grad-enabled BF16, uniform weight
flags and a direct backward call, even when autograd would skip it.

`Contract` assumes per-expert GEMMs and reductions implement the specified
row operations. The extraction, tensor views and packing, saved-state
round trip, hardware support and ordinary autograd accumulation are trusted.
The [correctness checks](CORRECTNESS.md) extend this result with derivatives,
public admission, preallocated buffers, quantized operands, cache behavior,
multiple pending backwards and metadata. They do not establish floating-point
accuracy, hook side effects, distributed weight wrappers, offload or debugging.
