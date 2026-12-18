<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Collective operations

[CollectiveOps.lean](CollectiveOps.lean) proves adjoint identities for
AllGather, ReduceScatter and AllReduce using the actual Python forward
and backward routes. AllReduce assumes a shared result and identical
incoming cotangents on all ranks. See [README.md](README.md) for the
communication and arithmetic assumptions.

[correctness.py](correctness.py) runs the constructor, registration, single-op
fuser and its autograd backward independently with the compiler switch
on and off. It executes the dense Python gather helper and observes the
native collective call. The fuser saves no tensors and returns no parameter
or extra gradients. Neither pass registers a custom op for these classes.
`fake_matches_real` uses that registration result and the shared fuser
gate to prove that even arbitrary custom metadata cannot affect the result.
There is no class-local fake implementation.

`metadata` specifies the communication primitive, shape, dtype, device,
strides and storage sharing with the operand of each pass. The singleton
routes preserve layout. On multiple ranks, gather and scatter allocate
dense results. AllReduce reduces a contiguous input in place and copies a
non-contiguous one. Its backward preserves the input gradient layout.
`gradient_rows` proves that the two passes recover the input row count
for positive rank counts and valid scatter inputs.

The trace uses a symbolic row count, trailing shape, device and dtype,
with one and three ranks to select the singleton and distributed branches.
First-dimension arithmetic generalizes the latter to a symbolic rank count.
Tensor and collective metadata semantics are assumed, including allocation
of contiguous results and preservation of layout during communication.
The checks exclude quantized tensors, fusion with other ops, arbitrary
side effects of mutation on other consumers and graph admission.
