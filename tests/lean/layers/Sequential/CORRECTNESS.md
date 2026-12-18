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

## Public call and cache

[check_admission.py](check_admission.py) runs the full Sequential class
with abstract modules. It extracts the first argument-count guard from
`OperationFuser.__call__`. [SequentialAdmission.lean](SequentialAdmission.lean)
proves that the groups consume exactly the original total arity. With
coherent groups and default kwargs, the forward returns the reference
state iff at least that many extra inputs are available. Surplus inputs
remain unused. The caller only sees the main result and extra outputs.

`stale_iff` and `invalidation` check a single named module with and
without a first forward, for ten possible edits. Index assignment,
registration, insertion, deletion by index, append, extend, pop and reset
invalidate the groups. Assigning or deleting a named child through
PyTorch's inherited attribute API leaves populated groups intact.
`replacement` characterizes when this is observable for arbitrary
old and replacement functions. For Identity replaced by ReLU on input
−1, both the output and the derivative differ. A minimal runtime check is

```python
m = te.ops.Sequential({"a": torch.nn.Identity()})
x = torch.tensor([-1.0], requires_grad=True)
m(x)
m.set_submodule("a", torch.nn.ReLU())
y = m(x)
y.sum().backward()
```

The observed output and gradient are −1 and 1. Both should be zero.
Assigning `m[0]` instead invalidates the cache. The extractor models
the inherited attribute operations as direct updates to the module map.

`keyword_iff` measures nine keyword routing cases over a plain module
between two basic operations. An index targeting the second occurrence
of a reused operation routes its kwargs to the first occurrence because
resolution uses object identity. The comparison uses the position of
the requested index. It does not assert how the child handles the kwargs.

## Multiple active graphs

[check_graphs.py](check_graphs.py) executes Sequential with a
`MakeExtraOutput` followed by either `AddExtraInput` or Identity.
It extracts cache transitions for all current and cached choices and
executes both basic operators' forward and backward methods using a
local fuser contract. [SequentialGraphs.lean](SequentialGraphs.lean)
proves that the value and optional gradients match the current
children iff the active cache selects the current child. `snapshot`
and `preserved` show that previous calls retain their operand and
operation snapshots through any subsequent sequence of calls, writes,
resets and edits. `any_order` and `adjoint` establish accumulation
independence and the pairing law for the graphs actually executed.

`two_graphs` checks a CPU example. With x = 1 and extra = 2 the
first forward returns (3, 1). Replace the second child by Identity,
update extra to 5 under `no_grad`, run again, and replace the second
child by `AddExtraInput` through indexing before either backward.
Use incoming gradients (2, 3) on the second graph and (1, 4) on the
first. The table gives the results for two ways of installing Identity.

| First replacement | Second output | Accumulated dx | Accumulated extra gradient |
|---|---|---|---|
| `set_submodule` | (6, 1) | 10 | 3 |
| Index assignment | (1, 1) | 10 | 1 |

This projection models exact integer arithmetic per coordinate. It
assumes default out-of-place operators, separate operands, no fusion
rewrite, ordinary PyTorch snapshots and gradient addition. The gradient
is with respect to the same extra leaf through a sequence of additive
updates made outside autograd. No operator here saves that leaf for
use in backward. This does not justify mutating tensors needed by
value-dependent derivatives.

## Comparison with Linear

| Obligation | Result and boundary |
|---|---|
| Admission, values and gradients | Grouping, side arity, calls and reverse composition are checked for arbitrary list lengths under child contracts. Keyword resolution uses finite profiles. |
| Real and fake | Sequential has no separate fake operator. Agreement of arbitrary group compositions follows from agreement on child outputs, saves and gradients. |
| Caches and runs | Named replacement is a counterexample. Snapshot stability, gradient accumulation and order are checked for the two-child family above. Shared parameters, hooks and arbitrary in-place updates require more contracts. |
| Linear-specific state | Children own parameter updates, recipes, delayed queues, TP/SP collectives, checkpointing and numerical error. Sequential owns the grouping cache. |
