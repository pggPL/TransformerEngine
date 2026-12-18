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

## Public checks

[check_admission.py](check_admission.py) executes the public constructors,
`op_forward`, `op_backward` and the dense `gather_along_first_dim` path.
It tries explicit and default groups and both `reduce_in_backward` flags.
The symbolic rank and row tests distinguish singletons, scalars and
divisibility of the leading extent. [CollectiveOpsAdmission.lean](CollectiveOpsAdmission.lean)
proves `admission_iff` and that the backward on a matching cotangent
accepts the output dimensions and restores the original leading extent.
On more than one rank a scalar raises IndexError in gather and RuntimeError
in scatter. Singletons bypass both checks. A valid distributed environment,
positive group size, compatible dense rank-local tensors, valid allocation
and successful backend calls remain assumptions.

## Per-tensor FP8

[check_fp8.py](check_fp8.py) repeats the eager and compiler-fallback
fuser traces with dense BF16-backed Float8Tensor operands, an existing
transpose and a per-tensor inverse scale. The checkout's
`_all_gather_fp8` gathers byte payloads, reuses the destination rank's
scale and invalidates the transpose. Reductions run through
`maybe_dequantize` before communication. The checks include primitive
dtype, row count, encoding and aliasing. Allocation, `make_like`, detach
and native dequantization are abstract. The model excludes block-scaled,
debug and storage-only inputs and assumes compatible rank-local shapes.

[CollectiveOpsFp8.lean](CollectiveOpsFp8.lean) treats a code as its
unscaled value. `scale_iff` proves that, for a nonempty local tensor, the
decoded gather agrees with gathering decoded inputs for **all** payloads
iff the rank scales are identical. With two ranks, scalar entries of
one and scales one and two, rank zero decodes the second rank's entry
as one instead of two. This explains the shared-scale premise in the
Python helper. The same issue affects ReduceScatter backward.
The gather and scatter pairing theorems therefore require shared scales
only on the side that gathers. `routes` reduces AllReduce to its existing
shared-output theorem. These pairings use decoded values and exclude
derivatives of rounding or scaling.
