<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Reviewing configuration changes

Start with the [public arguments](ARGUMENTS.md) and the [forward, backward
and metadata matrix](CORRECTNESS.md). Run a single topic with the same
Lean environment as the full suite.

```bash
python3 tests/lean/public_arguments.py
TE_LEAN_JOBS=1 bash qa/L0_lean/test.sh --correctness DPA:Admission
bash qa/L0_lean/test.sh --correctness NormLinear:Admission NormLinear:Sharding
```

In the tables, prepend the suite name and a colon to a topic, e.g.
`NormMLP:Quantized`. Passing only the suite name runs every topic plus
its value and correctness proofs. The links describe the precise profiles
and the [counterexamples](COUNTEREXAMPLES.md). A failed guard can be an
expected result. For instance, a configuration that the Python constructor
must reject should also fail the independent Lean predicate.

## What carries over from Linear

[Linear](../README.md#configurations-of-public-linear) has an explicit
configuration domain, rejection rules, a generator of valid blocks,
constructor and public call projections, separate metadata products
and an arithmetic model. Some profiles prove an equivalence of the form
`ValidConfig c ↔ ModelScope c ∧ PythonAccepts c`. Others fix the scope in
the type or by concrete inputs. `PythonAccepts` represents the checks
performed at the stated boundary. It can stop before device selection,
kernel launch or a later backward failure.

The rows below describe projections. A constructor proof for one set of
flags and a derivative for another apply together only on their intersection
with matching state and operands. Separate precision and TP checks do not
give the Cartesian product. The common assumptions include faithful
symbolic extraction and the local contracts linked from each row. These
topics separate numerical error from dispatch correctness. The
[GroupedLinear bound](Grouped/CORRECTNESS.md#per-expert-rounding-bounds)
uses the same coordinatewise error model as Linear for an overwrite
followed by ordered additions. Each bound needs product and addition
errors from the arithmetic contract. [LayerNormLinear](NormLinear/NormLinearJoint.lean)
and [LayerNormMLP](NormMLP/NormMLPRounding.lean) use the
[common accumulator proof](NormLinear/NormRounding.lean). The
[attention bound](MHA/MHARounding.lean) adds per-rank errors to the
collective error at selected projection outputs.

## Layers

| Suite | Topics and guaranteed properties | Remaining conditions and limits |
| --- | --- | --- |
| [Norms](Norms/CORRECTNESS.md) | `Admission` connects constructor and call checks to gradient requests and the derivative. `Precision` and `Blocks` check conversion, aliases and block layouts. `Replay` checks the frozen prefix and fuser reuse. `Training` joins validation, gradients and metadata. `Channels` proves fan-out accumulation. `Reshape` checks restoring a multi-axis block output. | The replay example uses two stages. Native norm arithmetic and arbitrary fusions require child contracts. |
| [NormLinear](NormLinear/CORRECTNESS.md) | `Admission` checks public training, partitioning and compilation. `Overlap` checks reductions and the frozen-weight case. `Quantized` checks cache reuse and accumulated writes. `Sharding` compares the real and fake FSDP2 weight path. `Attention` specializes child failures to MHA. `Replay` checks block recipes. `Joint` links admission, values, gradients and metadata. | The returned gathered norm can lose a gradient. FP8 workspace dtype and missing weight storage have distinct conditions. Hardware overlap and distributed FSDP behavior remain external. |
| [NormMLP](NormMLP/CORRECTNESS.md) | `Admission` checks projection widths, overlap flags, dispatch and workspace selection. `Quantized` checks physical layouts, operands and cache refresh. `Sharding`, `Checkpoint` and `Overlap` check FSDP2, recipe replay and the returned norm's gradient. `Fifo` checks which weight receives each queued gradient. `Joined` connects a public training profile to its derivative and slots. `Rounding` checks both FC updates. | The two FCs can require different numbers of delayed jobs. The TP derivative and low-precision probes use separate assumptions. |
| [Grouped](Grouped/CORRECTNESS.md) | `Admission` checks native support, TP sizes, buffers, trainability and delayed fallback. `Quantized` checks effective operands and cache reuse. `Queue` checks outstanding jobs. `Replay` and `Retention` check later calls and retained layouts. `Run` links the public geometry, gradient products and storage policy. `Calibration` checks the quantizer used with FP8 disabled. | Mixed trainability can suppress or misdirect weight updates. Inter-rank communication is external. |
| [Padding](Padding/CORRECTNESS.md) | `Admission` checks alignment, cache behavior and the condition for a grouped consumer to receive aligned rows. | The native copy contract and valid splits are required. The consumer may require stricter alignment. |
| [Rotary](Rotary/CORRECTNESS.md) | `Admission` checks effective width, odd-size rounding and the interleaved empty-sequence case. | Width uses real arithmetic. The trigonometric kernel and downstream rotation are outside the table contract. |
| [MLA](MLA/CORRECTNESS.md) | `Admission` checks support gates, accepted inputs and the column scale view. `Training` checks delivery and accumulation through the delegated Linear backward. | Valid kernel layouts and TP restrictions still apply. The view condition alone does not establish hardware support. |
| [DPA](DPA/CORRECTNESS.md) | `Admission` checks constructor, projected THD rejections, cache and graph breaks. `Backend` checks projected filters and recipe selection. `Flash` checks packing and reverse routing. `Unfused` checks expression order and the adjoint. `Padded` and `Packed` check trimming, splits and gradients. `Joint` links admission to the fused call, adjoint and metadata. | Native support and adjoints remain assumptions. Fused real/fake layouts have their own batch and dtype profile. |
| [MHA](MHA/CORRECTNESS.md) | `Admission` checks partitioning, attention kinds, masks and Q/K norm. `Boundaries` checks recipe and cache behavior. `Children` checks constructor options and the projection layout. `Training` checks admission, both projection layouts and the TP/SP adjoint. | Constructor acceptance need not imply backend support. TP uses fixed Python layouts and a per-rank child contract. |
| [Delta](Delta/CORRECTNESS.md) | `Admission` checks flags, gates, head partitions, tensor dimensions and cached offsets. `Context` checks recurrent state transfer and the distributed adjoint. `Cache` checks invalidation and gradient recording. `Types` checks dtype and device propagation. `Summary` proves the adjoint of affine state updates across ranks. `Padding` checks expansion, cropping and gradients. | The context route concerns GDN. Recurrence, collective delivery and valid offset values require separate contracts. |
| [Sparse](Sparse/CORRECTNESS.md) | `Admission` checks compressed and packed shapes. `Construction` checks child geometry. `Cache` checks table reuse. `Indices` checks local and compressed index formulas. `Boundary` checks the Python guards before cuDNN. | Discrete sorting and routing stay fixed along the derivative. The child attention implementation is assumed. |
| [Transformer](Transformer/CORRECTNESS.md) | `Children` checks constructor and forward routing into attention and the feed-forward block. `Pullback` checks the residual and frozen FC2 through the MLP's backward. | The reverse graph needs each child's local derivative, tuple layout and fixed random draws. |

## Fusible operations

| Suite | Topics and guaranteed properties | Remaining conditions and limits |
| --- | --- | --- |
| [Activations](Activations/CORRECTNESS.md) | `Admission` checks constructor and call rules and gradient requests. `Recipes` checks block metadata. `Interleave` checks gate permutation and its derivative. | A metadata calculation for a quantized operand does not differentiate the quantizer. |
| [Conversions](Conversions/CORRECTNESS.md) | `Admission` checks L2 warmup, RNG restoration and the row derivative. `Recipes` checks Quantize recipe guards and both quantizer slots. `Rank` checks L2 saved shapes. `Custom` checks factories. `Delayed` checks global scale and history updates. `Overlap` and `Cache` check outstanding calls and reuse. `Training` joins guards, values and gradient conversion. | Fresh-state results need compatible history on reuse. A same-class change may retain stale settings. |
| [CollectiveOps](CollectiveOps/CORRECTNESS.md) | `Admission` characterizes scalar, singleton and divisibility behavior, including the matching cotangent. `Fp8` checks decoding across ranks and the shared-scale condition. | Positive rank count, compatible inputs and collective semantics are required. AllReduce's adjoint uses a shared cotangent. |
| [Sequential](Sequential/CORRECTNESS.md) | `Admission` checks arity, keyword routing and stale plans. `Graphs` checks stored calls and gradient accumulation across edits. | Replacing a named child can leave a cached fuser. The composition assumes a valid plan and local pullbacks. |
| [ShapeOps](ShapeOps/CORRECTNESS.md) | `Admission` checks arity, shape inference and scalar failures in either direction. `Broadcast` checks reductions across a shared autograd node. | The value and metadata cases rely on compatible shapes, PyTorch strides and alias decisions. |
| [LinearOps](LinearOps/CORRECTNESS.md) | `Admission` checks the public plan, gradient frontier and overwrite. `Parallel` checks distributed derivatives. `Recipes`, `Replay` and `Userbuffers` check low-precision slots, fuser reuse and overlap selection. `Storage` checks initialization and retained FP8 buffers. `Training` joins gradient delivery, distributed products and dispatch. `Refresh` tests a second recipe. | Weight writes need the stated alias conditions. Successful overlap selection does not verify asynchronous execution. |
| [GroupedOps](GroupedOps/CORRECTNESS.md) | `Admission` checks sizes and routes. `Delayed` checks enqueue, drain, the derivative and accumulation over microbatches. `Quantized` compares effective operands with and without replay. `Experts` covers quantized split and packed experts. | Ordered writes require stable operands and destinations. Incoming gradients and native storage use the linked profiles. |
| [Elementwise](Elementwise/CORRECTNESS.md) | `Admission` checks bias partitioning, calls and backward requests. `Recipes` checks quantized metadata. `Parallel` checks partitioned bias and its gradient. | Dropout uses a fixed mask. Broadcast, dtype and stochastic contracts are local assumptions. |
| [MoE](MoE/CORRECTNESS.md) | `Admission` checks EP buffer fields and guards. `Routing` checks channel and eligibility rules. `Transport` checks BF16 and MXFP8 layouts under eager and graph-mode receive counts. `Overlap` checks fused gradients. `Window` checks allocation and reuse of symmetric storage. | Expert arithmetic, global slot ordering, overflow policy and native message delivery need separate contracts. |

## Small review checks

Adding a keyword such as `test_flag=False` to `Linear.forward` changes the
signature and requires a classification. A comment on the same line leaves
the check unchanged. After reviewing a new field, change an argument or
an output slot in an isolated copy and run the relevant topic. This
distinguishes detecting a signature change from proving the behavior
affected by it.
