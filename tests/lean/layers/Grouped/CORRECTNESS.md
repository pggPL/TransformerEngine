<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# GroupedLinear derivatives and metadata

`GroupedDerivative.layer_derivative` relates the extracted Python output to
the delivered input, weight and bias gradients. It pairs each expert's output
with the matching rows of the incoming gradient and includes the cotangent
of any separately returned bias. The proof specializes
`TELinear.backward_exact` to a single row, inducts over each expert batch
(including empty ones) and adds the three directional derivatives.

The derivative assumes exact real GEMMs and reductions, both input and
weight gradients requested, a first microbatch and no prior ordinary
weight gradients. It covers both routes, saved and reconstructed input,
fused accumulation and delayed writes. `main_grad_sum` proves that one
overwrite followed by additions leaves each fused buffer equal to the sum
of that expert's weight gradients for any nonempty list of microbatches.
Each call drains its own delayed work. The separate [value checks](README.md)
also cover frozen weights and inputs.

There is no standalone fake implementation of this module. The extractor
runs 1,024 Boolean assignments on the actual eager constructor, forward,
backward and drain. It normalizes packing flags to supported layouts and
captures returned biases, restored operands, offsets, gradient slots and
the explicit delayed write. `GroupedMetadata.metadata` compares the trace
to a separate shape, dtype, device and optionality specification.
`fake_real` establishes agreement for two child implementations satisfying
the metadata contracts. The contracts assume contiguous BF16 buffers,
dense logical grouped storage, view-preserving splits and int64 indices.

Metadata uses the first microbatch with empty ordinary gradients. The
extractor calls backward directly and observes ordinary autograd slots
before PyTorch accumulates them. It samples splits [128, 0, 256] and
widths 128 and 256. Generalization assumes the same control flow. This
does not establish FakeTensor dispatch, strides of noncontiguous inputs,
CUDA behavior, quantized execution, floating-point error or interleaved
pending microbatches.
