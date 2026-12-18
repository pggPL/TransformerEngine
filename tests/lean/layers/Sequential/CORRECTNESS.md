<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Sequential derivatives and metadata

Sequential delegates differentiation to autograd. [correctness.py](correctness.py)
observes the forward port order and transposes the routing of side tensors.
The concatenation rule sends the last group's incoming side gradients to
that group, preserving their order. The reverse pass prepends its returned
side input gradients to those from later groups.

[SequentialCorrectness.lean](SequentialCorrectness.lean) proves this rule
by pairing tangents and cotangents. Use one child differential per group
at the saved primal values. Each child supplies its adjoint and the scalar
pairing of its parameter gradients with the chosen parameter directions.
`reverse_chain` proves by induction that the reverse fold consumes the right
number of side gradients, produces the right number of side input gradients,
and satisfies the adjoint identity including the sum of those parameter
terms. `sequential_adjoint` connects it to the original ungrouped differential
through [sequential_correct](Sequential.lean).

There is no separate Sequential fake kernel. `tape_order` proves that saved
contexts are visited in reverse group order. `fake_real` derives agreement
of forward outputs, saved contexts and backward results from local child
contracts. Instantiate the tensor type with complete metadata, including
shape, strides, dtype, device and optionality, and the saved type with the
full child context. The same proof covers arbitrary list lengths.

The proof assumes autograd follows the traced calls, a coherent grouping
cache, sufficient external inputs and matching output cotangents. For a
public call, start with empty side outputs and an empty accumulator for
side input gradients. Named internal channels, repeated parameter storage,
nondefault kwargs, hooks and in-place interference are outside this model.
