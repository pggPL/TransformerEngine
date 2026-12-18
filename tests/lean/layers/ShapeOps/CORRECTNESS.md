<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Shape operation metadata

`Identity`, `Reshape`, `AddExtraInput` and `MakeExtraOutput` use regular
PyTorch operations. [correctness.py](correctness.py) runs the registration
method to check that both custom-op slots are absent, then lowers the eager
fuser methods using the same trace as [the value proof](ShapeOps.lean).
That proof covers both values and the directional derivative of the
forward loss, including the in-place and unused-output branches.

[ShapeOpsCorrectness.lean](ShapeOpsCorrectness.lean) gives each primitive
a contract over shape, stride, dtype, device and storage identity.
`metadata` checks the main and side outputs, gradients, saved shape and
buffer aliases. `fake_real` uses the shared [fuser](../Norms/Fuser.lean)
dispatch theorem and derives agreement under these contracts for separate
real and fake interpretations of the same operator calls.

The inputs use matching shapes, devices and dtypes for addition, with
fresh dense outputs for out-of-place addition. Shape products match after
inference. PyTorch supplies the reshape view decision and strides. A copy
must allocate distinct dense storage. Storage IDs are abstract labels
shared across interpretations. Detached views preserve storage metadata.
The trace uses two source axes and three target axes. Broadcasting, type
promotion, overlapping views, shape inference and alternate fusion passes
are outside this check.

## Public call and shape inference

[check_admission.py](check_admission.py) runs `BasicOperation.forward`
with a transient fuser stub. It extracts the fuser's argument-count guard
and observes the shape arguments passed by the actual reshape methods.
[ShapeOpsAdmission.lean](ShapeOpsAdmission.lean) checks arity, the
existence and uniqueness of an inferred dimension, and the extra
nonempty-argument requirements of the variadic calls. The native shape
rule allows nonnegative axes, at most one −1, and equal element counts.
Inference requires the product of the other axes to be nonzero.
`public_step` connects admission for resolved shapes to the value proof.

`scalar_failure_iff` identifies two failures even with compatible
element counts. For `te.ops.Reshape(())` on a one-element vector,
forward invokes `reshape()` without a shape. For `te.ops.Reshape((1,))`
on a scalar requiring a gradient, backward makes the same call using the
saved empty input shape. Both raise `TypeError`. The rank probes use
empty and representative nonempty tuples, assuming that the same shape
unpacking rule applies at every rank. Internal channel bindings are
outside the public arity model.

## Broadcasting across operations

[check_broadcast.py](check_broadcast.py) runs the forward and backward
of `_OperationFuserAutogradFunction` with actual `Reshape` and
`AddExtraInput` operators on a prepared plan. It compares a shared node
with two separate nodes. Each vector has width 1 or a common symbolic
width n greater than one. The extra input needs its gradient. The plan
varies the main gradient request, in-place addition and compile flag.
The primitive contracts cover one-axis broadcasting, legal reshape and
the sum to input size at each autograd node boundary.

[ShapeOpsBroadcast.lean](ShapeOpsBroadcast.lean) checks output width
and gradient reductions. A mismatch occurs exactly when the two
operations share the node, the main input requires a gradient and its
width expands from 1 to n. The unreduced gradient reaches the reshape.
In-place addition into a shorter extra input is a separate forward error.

A CPU witness uses `x = torch.tensor([1.], requires_grad=True)` and
`e = torch.tensor([3., 3.], requires_grad=True)`. The call
`te.ops.Sequential(te.ops.Reshape((1,)), te.ops.AddExtraInput())(x, e)`
returns [4, 4], then backward on the sum raises a reshape error.
Calling `te.ops.AddExtraInput()(te.ops.Reshape((1,))(x), e)` instead
gives gradients [2] and [1, 1]. This comparison assumes the individual
operators' broadcast behavior should survive grouping.

## Comparison with Linear

| Obligation | Result and boundary |
|---|---|
| Admission, values and gradients | Source checks cover arity, shape inference and the linear maps on logical entries, with in-place and unused-output branches. Scalar reshape is a counterexample. |
| Real and fake | The registration and fuser route are checked. There is no separate fake kernel. Reshape copy decisions and stride rules come from PyTorch contracts. |
| State and parallel execution | These four operations own no parameters, delayed-gradient queue, weight cache, TP/SP collective, recipe or checkpoint policy. Fusion into a neighboring layer needs the corresponding fuser contract. |
| Open inputs | The broadcast comparison covers one axis. General broadcasting, dtype promotion, internal channels, overlapping views and backend rounding remain open. |
