<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNorm and RMSNorm registration

[correctness.py](correctness.py) runs each public class and its
`ops.basic` parent through the [single-operation fuser](FUSER.md),
including argument packing, both registered implementations, context
setup, saved tensors, autograd backward and parameter routing. It
compares both gamma conventions. The eight schedules cover eager,
compiled fallback, and real and fake dispatch with forward, backward
or both registered. Missing registrations are injected independently.

`NormChecks.dispatch` proves that every extracted schedule meets
`expected` over symbolic dimensions. `same_metadata` compares the two
registered implementations directly. Training saves an input alias
or converted copy, a row statistic for RMSNorm or two for LayerNorm,
and the effective dtype. The proof checks output, input gradient and
parameter gradients including absence of an RMSNorm bias. It distinguishes
the number of saved tensors cleared in eager mode from the compiled count.
The proxy records `clear_tensor_data` requests and protects inputs,
parameters, upstream gradient and output. It does not model allocator reuse.

The profiles have two leading dimensions, one or two normalized dimensions,
FP32 input and parameters, optional BF16 autocast, training or inference,
and independently dense or quantized input and cotangent. The assumed
kernel metadata is dense, with FP32 statistics and gradients at compute
precision before autograd accumulation. `admission` checks the priority
of keyword, compiled noncontiguity and incompatible-shape errors at
`pack_forward_args` using short-rank and mismatched-suffix witnesses.
Successful packing alone says nothing about a strided kernel invocation.

`quantized_output` covers an additional forward profile at
`fuser_forward` with a downstream internal current-scaling FP8 quantizer,
BF16 autocast, rowwise usage and optional columnwise usage.
[correctness_fp8.py](correctness_fp8.py) follows the kernel result through
the storage's `view` and `_view_transpose`, and the fake through the
quantizer's `inner_tensor_specs` and allocation. It checks matching
data, optional transpose and scale buffers, the following saved slots,
and isolation of the caller's quantizer from usage updates. Dimensions
are positive. A two-axis normalized suffix uses the singleton branch
when its first axis equals one and the symbolic branch for `d.n > 1`.
The kernel contract supplies a separate transpose exactly for columnwise
usage without non-TN support. The storage constructor and flattening
protocol are fixtures.

`registered_derivative` uses gradient presence in the fake trace and
the normalized dimensions to specialize the [value proof](README.md)
to the active training path. The value trace and registration trace are
separate. Their connection relies on the checked preservation of arguments
and results and the same compute implementation. The derivative applies
to effective real operands for positive epsilon under the native contracts.
The trusted boundary includes symbolic execution, tensor operations,
dequantization and casts. CPU offload, other output formats, ONNX,
multi-operation fusion, Dynamo compilation and finite precision are outside
this theorem.
