<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# PyTorch layer contracts

Each row links to the behavior, assumptions and limits of a check.
[MultiheadAttention](MHA/README.md) is a short example with a flag table,
all return forms and a [Lean reference](MHA/MHASpec.lean).
See the [correctness matrix](CORRECTNESS.md) for backward and compilation
coverage and the [memory index](MEMORY.md) for peak storage.

## Running a check

Use the [Lean setup](../README.md) once. Run from the repository root in an
isolated environment. The extractors execute Python from the checkout.

```bash
bash qa/L0_lean/test.sh --layers MHA
bash qa/L0_lean/test.sh --layers DPA MHA Transformer
bash qa/L0_lean/test.sh --layers
bash qa/L0_lean/test.sh --correctness MHA
bash qa/L0_lean/test.sh --memory
bash qa/L0_lean/test.sh
```

These run one value suite, the attention composition, all layer value suites,
the MHA correctness checks, all memory suites, and the full checks including
Linear, respectively.
A named suite checks its own contract assuming its children.
The runner compiles shared Linear
dependencies only for suites that import them. Set `TE_LEAN_JOBS=1` to
limit concurrency (default 4). Timings include extraction and compilation.
`TE_LEAN_CHECK_EXTRACTION=1` also replays all Boolean assignments for
tracers using [explore](../symbolic.py). Other tracers use their own profiles.

## Layer index

| Suite | Property checked under its local assumptions |
| --- | --- |
| [Linear](../README.md) | Gradient delivery, buffer updates, delayed work and compilation metadata |
| [Norms](Norms/README.md) | LayerNorm and RMSNorm values, gradients and directional derivatives, including the basic ops |
| [NormLinear](NormLinear/README.md) | Gradient contributions from returned input, normalization and bias |
| [NormMLP](NormMLP/README.md) | Both projections, activation, saved values, replay and gradients |
| [Grouped](Grouped/README.md) | Three experts, split order, empty slices and immediate or queued gradients |
| [Padding](Padding/README.md) | Minimal aligned lengths and forward and backward round trips |
| [Rotary](Rotary/README.md) | Position scaling, frequencies and channel pairing |
| [MLA](MLA/README.md) | Query projection, rotation, saved operands and backward routing |
| [DPA](DPA/README.md) | Backend preference, arguments, checkpointing and padded two-policy gradient masks |
| [MHA](MHA/README.md) | Q/K/V sources, normalization order, bias and output tuple |
| [Delta](Delta/README.md) | Four delta attention variants, layouts, kernel arguments and recurrent state |
| [Sparse](Sparse/README.md) | DSv4 attention, index selection, compression and packed capacity |
| [Transformer](Transformer/README.md) | Residuals, DropPath, parallel branches, cross-attention and final normalization |

| Additional ops | Property checked under its local assumptions |
| --- | --- |
| [Activations](Activations/README.md) | 19 operations, operand order, scaling, routing and conditional derivatives |
| [Conversions](Conversions/README.md) | Quantize choices and L2 normalization values and derivatives |
| [Elementwise](Elementwise/README.md) | Bias reductions, constant scaling and fixed-mask dropout gradients |
| [CollectiveOps](CollectiveOps/README.md) | Gather, scatter and reduction with their backward conventions |
| [LinearOps](LinearOps/README.md) | BasicLinear and Linear values, gradients, write destination and overwrite protocol |
| [GroupedOps](GroupedOps/README.md) | Batched and grouped projections, scaled bias and accumulation |
| [MoE](MoE/README.md) | Token and routing-weight dispatch, combination and their adjoints |
| [ShapeOps](ShapeOps/README.md) | Views, extra inputs and outputs, gradient routes and in-place updates |
| [Sequential](Sequential/README.md) | Operation grouping, execution order and side channels for arbitrary list lengths |

[The inventory](../layer_suites.py) compares explicit class imports from
`module`, `attention` and `transformer` in the PyTorch package with this set
of suites. It excludes InferenceParams and UserBufferQuantizationMode.
It also checks the basic ops exports, ops.Linear and ops.Sequential.
Internal fusions, base classes and exports from other packages are outside
that inventory. A mapped name says which suite to inspect. It gives no
guarantee that every argument or execution path is covered.

## What to review when changing a feature

1. Read the suite README and the reference in `*Spec.lean` or the small
   suite's main Lean file. Identify the observable change, including gradient
   destinations and optional outputs. Keep the reference independent of
   Python extraction.
2. In `extract.py`, bind the new argument to the real Python call. If the
   feature only changes dispatch, check what reaches the child and compare
   the resulting expressions. For example, MHA forwards
   `checkpoint_core_attention` while DPA decides when to replay.
3. For a semantic change, update the affected formula and local lemma.
   In MHA, `qk_norm_before_rope` belongs to `prepare` and `operands_correct`.
   A new optional output belongs to `output` and `output_correct`. A changed
   child contract also needs a check of its callers and adapters.
4. Run the affected suite and try a deliberately wrong operand or dropped
   output in a scratch copy. Run all suites when shared traces or child
   contracts change. Review any new hypothesis explicitly. Generated
   `Extracted*.lean` files stay in a temporary directory.

[Composition.lean](../Composition.lean) uses DPA's theorem to discharge
MHA's attention assumption and MHA's theorem for both attention stages
of TransformerLayer. This requires an available backend, valid requests,
checkpoint transparency, the projection contracts and compatible abstract
tensor representations. The MLP and final normalization remain assumptions.
The three extractors exercise different concrete profiles. Composition
connects their value models and does not establish that one Python call
satisfies all three profile restrictions.

## Interpreting a passing run

Lean checks the extracted expressions for all inputs quantified by each
theorem. The translation, selected Python profiles, tensor stubs and native
contracts remain trusted. Real arithmetic omits GPU rounding. A proof of
routing alone says nothing about a kernel's numerical implementation.

Some theorems characterize a failure. The [NormLinear](NormLinear/README.md)
and [NormMLP](NormMLP/README.md) checks isolate missing trainable bias
gradients when a weight is frozen. [LinearOps](LinearOps/README.md) checks
a conditional double write when autograd retains an alias. A fix should
remove the exceptional case from the theorem and prove the stronger
contract. Keep the intended reference unchanged.
