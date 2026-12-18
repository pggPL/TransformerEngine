<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# GroupedLinear storage

`GroupedStorage.forward_memory` and `backward_memory` cover one eager
BF16 training call with three experts, applied bias, trainable inputs
and weights, and one optional queued weight gradient. The extractor runs
both split and GroupedTensor code, including packing, tensor saves,
gradient allocation, reductions and queue drain. It checks both input
save policies, separate and packed parameters, fused and ordinary weight
gradients. Traces use splits [128, 0, 256] and widths 128 and 256. The
formulas assume this control flow for other valid sizes.

`Request.start` includes the input X, weights, biases B, three device
int64 split sizes, a BF16 main gradient when fused and other live storage.
Saved views and parameters alias resident data. The split path allocates
output Y. GroupedTensor also retains three arrays of four int64 offsets.
The [offset binding](../../../../transformer_engine/pytorch/csrc/extensions/misc.cpp)
requests 16-byte alignment, so the [bulk allocator](../../../../transformer_engine/pytorch/csrc/extensions/allocate.cpp)
reserves 112 bytes including its 16-byte alignment allowance. Packing
discrete biases temporarily adds B. The forward peak compares offset
creation and GEMM with packed bias still live.

Backward starts with forward storage plus a fresh Y-sized cotangent.
`bwdExtra` compares reductions, input GEMM and weight GEMM. GroupedTensor
retains a 2B FP32 bias accumulator while the B-byte cast and gradients
are live. Fusion reuses the main gradient. Otherwise a weight-sized
buffer is allocated even when the GEMM is deferred. A queued grouped
GEMM keeps the offsets until the drain. A queued split GEMM computes
a second, discarded bias gradient. `drainExtra` includes this cost.
The complete peak takes the larger of the main backward and drain peaks.
The caller retains inputs, outputs, incoming gradient and returned
gradients. The queue is empty at exit.

Assume dense contiguous tensors, one device, no preallocated outputs,
no prior ordinary gradients and no extra autograd references. The
storage contracts include alias-preserving views, one shared allocation
for packed experts, and scratch coexisting with results. For split bias
reduction, scratch is the peak excess over completed bias bytes. Warm
workspace caches belong in the external baseline. Excludes allocator
rounding, CPU bookkeeping, offload, quantization and optimizer work.
