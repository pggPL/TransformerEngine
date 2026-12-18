<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# PyTorch layer contracts in Lean

Run this CPU check from the repository root with Python 3.10 or later, elan
and Git. The first run downloads the pinned Lean and Mathlib dependencies.

```bash
(cd tests/lean && lake update && lake exe cache get)
bash qa/L0_lean/test.sh
```

With a prebuilt Mathlib for Lean 4.34.1, export its `LEAN_PATH` before
running the script to reuse it. The script runs selected Python source from
the checkout. Run it in an isolated environment without credentials.

Use the [layer index](layers/README.md), [correctness matrix](layers/CORRECTNESS.md)
and [memory contracts](layers/MEMORY.md) to choose individual checks.
Run `python3 tests/lean/public_arguments.py` to check the [argument
inventory](layers/ARGUMENTS.md) against the checkout without building Lean.
Append a topic to limit a correctness check to its imports and its proof,
as in `bash qa/L0_lean/test.sh --correctness DPA:Admission`.
For example, `bash qa/L0_lean/test.sh --correctness MHA` runs the MHA value,
backward and metadata proofs. Use `--layers MHA` for just the value suite or
`--memory MHA` for forward and backward memory peaks. The default command
above runs all three families and the complete Linear checks below.

## Linear gradient and compilation checks

- [Policy.lean](Policy.lean) checks that a requested gradient is delivered
  exactly once. A trainable bias still needs its gradient when the weight
  is frozen. A frozen bias must not receive a delayed gradient.
- [Queue.lean](Queue.lean) checks overwrite, accumulation and delayed writes.
  Enqueueing leaves the physical weight buffers unchanged. A successful
  pop removes one pending job.
- [Operator.lean](Operator.lean) compares one step with a reference operation
  under explicit GEMM, reduction and addition contracts. [Gradient.lean](Gradient.lean)
  relates the resulting buffers to the directional derivative of the outputs
  paired with their incoming gradients.
- [Runs.lean](Runs.lean) checks every modeled execution with FIFO ordering.
  [Complete.lean](Complete.lean) proves that a flushed execution exists for
  any finite list of microbatches sharing a local weight. After one fused
  overwrite followed by additions, `main_grad` equals the sum of the
  individual `dYᵀ X` products and gives the derivative of the summed loss.
  [Rounding.lean](Rounding.lean) bounds the accumulated error given local
  error bounds for the operations.

## Values from the Python implementation

[public_linear.py](public_linear.py) calls the checkout's public
`Linear.forward` with preconfigured module state. It runs the weight, bias
and quantizer helpers, checks the constructed `LinearFwdArgs` and follows
the compile guards and eager fallback. The eager route uses `_Linear`.
The compiled op is modeled by its Python implementation and context setup.
[values.py](values.py) runs backward and, when selected, `backward_dw`.
The actual GEMM wrapper passes symbolic tensors to `tex.generic_gemm`.
Their expressions record the operands, bias, extra input gradient and
in-place writes. The extractor merges branches into `ExtractedValues.lean`.
For example, zeroing the saved input just before a delayed weight GEMM
changes the generated product to `t.nt 0 a.g` even though its shape is unchanged.

[Values.lean](Values.lean) specifies the expected values independently.
[ValueProofs.lean](ValueProofs.lean) checks five properties under `TexContracts`.

- `values_correct` checks the output, optional returned input and bias, delivered
  gradients, final `main_grad` and the workspace available for the next call.
- `plain_refines` relates the unquantized result to `Joint.refStep`.
- `plain_derivative` proves that the delivered gradients give the directional
  derivative of the extracted unquantized forward paired with the incoming
  gradients. It starts with zero `main_grad` and freezes unrequested directions.
- `refresh_then_reuse` proves that a first FP8 microbatch refreshes the cache.
  Reusing it on the next call agrees with rebuilding it when both weight
  quantizations give the same matrix.
- `main_grad_sum` covers any nonempty list of fused updates with a first
  overwrite followed by additions. Each call finishes its own delayed work.
  Only `main_grad` is threaded through this fold.

The value trace uses two-dimensional local tensors with symbolic positive
extents, BF16 activation and parameter types, and an initially empty queue
and empty ordinary gradients. It models one unsplit weight, optional bias,
a possible gradient from returning the input, and dense or Float8CurrentScaling
operands on hardware supporting non-TN GEMMs. It varies the gradient requests,
accumulation, overwrite, delay, microbatch markers, workspace presence, saving
the original input, both backward overrides, returning the bias and
compilation. The 17 flags include redundant and unreachable assignments.
Use `TE_LEAN_CHECK_EXTRACTION=1` to compare the generated decisions with
ordinary Python Booleans for all 131,072 assignments.

Quantizers denote arbitrary deterministic functions returning effective real
matrices. The FP8 result specifies which operands enter each product and
which gradient is reduced. It makes no claim about differentiating through
quantization or hardware rounding. Both value extractors assume a prepared
module, value-preserving entry and exit hooks, and faithful saved tensors.
They rely on PyTorch to deliver ordinary gradients once, including gradients
of a bias returned separately or added after communication. They do not run
Dynamo, the dispatcher, ONNX export, debug mode, CPU offloading, parameter
splitting or distributed weight wrappers.

## Configurations of public Linear

[LinearConfig.lean](LinearConfig.lean) defines `LinearConfig` and `ValidConfig`.
A block fixes a recipe, parallel mode, communication backend, overlap,
backward precision and sharding policy. Its remaining axes form a Cartesian
product. Edit these definitions when changing the supported combinations.

[admission.py](admission.py) reads the enclosing Python conditions for the
rejections in `WeightGradStore.__init__`, `_linear_forward_impl` and
`_linear_backward_impl`. It also runs recipe initialization and
`check_recipe_support` for the modeled recipes, overrides and compilation
modes. This uses standard dataclasses, default environment settings and
successful device capability checks. A custom recipe stands for a supplied
quantizer factory. The factory itself is outside the check.

[Admission.lean](Admission.lean) proves `valid_iff_python` for every
`LinearConfig`, including those omitted by the block generator.

```lean
ValidConfig c ↔ ModelScope c ∧ PythonAccepts c
```

`ModelScope` fixes the routes, request and replay combinations, cache
states and representation of plain precision. `PythonAccepts` checks the
extracted rules for backward precision, compilation, delayed writes and
saving the input. For example, DelayedScaling rejects saving the original
input when backward needs it for the weight gradient. With a frozen weight
or inference, the flag can be true. `python_linear_correct` applies the
value proof to any in-scope configuration passing these guards.

[ExportConfig.lean](ExportConfig.lean) exports all 2,964 blocks.
[constructor.py](constructor.py) runs the checkout's `Linear.__init__` on
1,296 distinct projections of those blocks, with a stub base class, initialized
communicators and abstract parameter allocation. It compares the effective
flags and weight-gradient scheduling with the prepared module and checks
the public argument names. This is a separate Python check on accepted cases.
[profiles.py](profiles.py) executes the public entry point on each of the
19,050,180 configurations with symbolic matrix operands. It checks the number
of distinct Python argument assignments in each block. It also runs 80
additional manual FSDP cases for workspace reuse and two FSDP2 cases
with an FP32 weight under BF16 autocast. The latter track which operand
reaches dgrad. The symbol `a.w` represents the cast weight.
The default worker limit is the smaller of 24 and the CPU count. Set
`TE_LEAN_JOBS` to adjust it. Both modes of the QA script run this entire
product. The optional concrete comparison only affects the separate
symbolic decision trees.

Python checks the returned aliases, requested gradients, unmodified public
input, delayed queue and untouched buffers. It groups expressions for each
field into 180 keys. Every observation for the same key must agree. Each
completed block contributes its exact axes to `CheckedBlocks.lean`.
[ConfigProofs.lean](ConfigProofs.lean) proves `coverage` by checking equality
of the completed and required lists, including their contents and order.
`linear_correct` proves that every valid configuration is covered and that
the result assembled from the extracted expressions equals the matrix
specification under `TexContracts`. It covers both ways to reduce the bias.
This trusts the Python execution, mapping of flags to arguments, field
classification and reporting of completed blocks.

| Axis | Choices and constraints in the value model |
| --- | --- |
| Recipe | Plain, DelayedScaling, Float8CurrentScaling, Float8BlockScaling, MXFP8BlockScaling, NVFP4BlockScaling and selected CustomRecipe quantizers including MXFP4, identity and hybrid |
| Communication | Single, row or column TP with optional SP. Userbuffers has 12 overlap choices for plain, current, delayed and MXFP8. cuBLASMp adds NVFP4 and uses six choices with or without retained input. |
| Sharding and cache | Off, manual FSDP or FSDP2. Microbatch marker absent, first or subsequent. Cached hits and refreshes require a cacheable weight. Identity and hybrid examples use no marker. |
| Gradients | All input and weight requests, including neither. Bulk overlap uses both gradients when enabled. Bias may be absent, frozen or trainable, applied or returned. Returning the input varies independently. |
| Weight write | Immediate or delayed, with optional fused accumulation or explicit overwrite. Bulk wgrad excludes delay as required by `WeightGradStore`. |
| Precision | Regular, high-precision or dequantized backward where modeled. Overrides disable backward overlap. DelayedScaling runs eagerly and allows saving the input only without a weight gradient. |
| Boundaries | Training includes quantized dgrad and inference includes quantized output for the modeled destination formats. cuBLASMp reduce-scatter and bulk wgrad constrain the destination. Differentiable quantized outputs are outside this model. |
| Replay | Both checkpoint modes and ordinary training, with and without compilation where supported. Inference has no replay. |

[collectives.py](collectives.py) models all-gather, all-reduce and
reduce-scatter. It tracks row and column operands separately. Row-scaled
NVFP4 checks the source and axis of each rescaling factor. Manual FSDP
executes the Python split and gather wrappers with abstract shards. FSDP2
assumes a materialized parameter and exercises workspace reconstruction.
Replay assumes identical effective scales and randomness. A prepopulated
cache represents the current quantized weight.

[Parallel.lean](Parallel.lean) specifies rank-local products and communication
order. [ParallelProofs.lean](ParallelProofs.lean) checks both ways to add a
returned input gradient, quantization relative to communication and the
MXFP4 and hybrid fallback paths. For unquantized TP and SP, `column_tp`,
`row_tp`, `column_sp` and `row_sp` relate the results to sums over any number
of ranks given collective equations and a bijection of local and global
rows. `stack_shard` and `shard_stack` prove both round trips.

The domain describes effective flags for the prepared 2D BF16 module.
The proof assumes the bindings of Python predicates, including available
quantizers, effective bulk overlap and live tensors of compatible shapes.
A new direct rejection in the selected forward or backward bodies needs
classification. A change inside a called helper may escape extraction.
Equivalence to every legal Python call, field validation by Pydantic,
arbitrary factories, synchronization, buffer lifetimes, numerical accuracy,
RNG restoration and hardware support remain outside the proof.
The fake and real metadata checks below have a separate domain.

## Function contracts

Edit the preconditions and postconditions in [Contracts.lean](Contracts.lean).
[ContractProofs.lean](ContractProofs.lean) registers proofs with `@[spec]`.
Lean's experimental `mvcgen` tactic then checks the caller using those
contracts. The `step_spec` proof only needs the public effects below.

| Modeled call | Requires | Guarantees |
| --- | --- | --- |
| `linear` (forward and backward) | Kernel contracts, local weight, ordered writes, fresh cache on reuse | Reference output and logical state. Deferring a weight write adds one job and preserves its physical buffers. |
| `backwardDW` (delay enabled) | A queued job if the weight is trainable | Run the hooks and commit the oldest job if present. Preserve the logical gradients, cache and marker. |
| `step` | Linear preconditions and an empty queue | Return the reference output, leave the queue empty and put the reference gradients in the physical buffers. Run the delayed hooks iff delay is enabled. |

Logical gradients include all queued updates. The hook flag records the
call to the hook dispatcher. Its side effects are outside the model.
`empty_trainable` checks the failure case separately. Try changing the
guard in `step` from `a.cfg.w.delay` to `deferred a`. This loses the hook
call for a frozen weight and breaks the caller proof.

[delayed_grad.py](delayed_grad.py) wraps the checkout's
`_accumulate_delayed_grad` only during extraction. It checks shapes, dtype,
source rows, frozen parameters, and in-place addition to an existing grad.
It also runs on one, two and three parameter splits with independently
chosen trainability and prior gradients, twice per case. These are Python
checks over abstract tensors. Lean does not translate or prove the decorator.

## Symbolic extraction

[symbolic.py](symbolic.py) handles two kinds of code. For pure Boolean
assignments, `column_policy` reads the Python syntax trees of the real
and fake weight-quantizer blocks and `_cache_for_recompute`. It translates
conditionals into Lean `if` expressions with local bindings. An unknown
predicate or statement in the selected blocks fails extraction.
`weight_columns` proves which calls need column data when these blocks
run. `local_weight_columns` proves agreement for a non-distributed weight.
The enclosing branches and input bindings are assumptions of these lemmas.

For code that calls helpers or mutates tensors, `explore` runs the checkout
with Boolean stand-ins. It records each flag's first truth test, then
replays the other branch with the same earlier choices. Unread flags stay
free. For example, an uncast FP8 weight can carry
`if c.w32 then .fp32 else .bf16` as its logical dtype without splitting
execution. Testing whether a cast aliases its input can force a split.
The extractor orders the resulting decisions by axis, merges identical
branches and emits a Lean expression for each field.

This assumes deterministic replay with fresh operands. Flags must be
observed by truth tests or supported comparisons. Python identity tests
such as `flag is True` and type inspection can bypass the tracer. To check
the decision trees against ordinary Python Booleans for all assignments,
run the optional exhaustive comparison after changing the extractor or
the source fragments. It also checks the symbolic dtype expressions.

```bash
TE_LEAN_CHECK_EXTRACTION=1 bash qa/L0_lean/test.sh
```

The normal run still enumerates categorical choices such as recipe and
parallel mode. When a path reads every flag, the worst case is exponential.
The proof trusts extraction in both modes.

## Fake and real metadata

[metadata.py](metadata.py) runs the checkout's forward, context setup and
backward on two independent sets of abstract operands. It checks both
compile guards on the modeled arguments before running the real path.
It emits separate fake and real functions per profile in `ExtractedMeta.lean`.
[Compile.lean](Compile.lean) checks equality for each profile's entire
configuration type and symbolic dimensions. Python also checks the
output's requested grad flag against the input flags.

The nine slots in [Metadata.lean](Metadata.lean) cover the forward output,
new workspace, four saved tensors and three backward results. Each slot
records absence, a named alias or a tensor. Quantized slots include logical
dtype, format family, quantizer role and ordered inner buffers. Fresh native buffers are assumed
dense on the input device. Their strides follow from the shape. Aliases
refer to the original object. GPU tests compare actual strides.

The eight products below describe 271,776 configurations. One execution
can represent many configurations. The script prints separate path counts
for fake and real. The axes in `metadata.py` are authoritative. Profiles
can overlap and include unreachable cases.

| Profile | Cases | Coverage |
| --- | ---: | --- |
| Core | 124,416 | Plain and Float8CurrentScaling, mixed precision, TP/SP, backward overrides, caches, primary weights and FSDP2 |
| Blocks | 93,600 | Block quantizers, backward overrides, gradients, saves, mixed input and weight dtypes, cache and TP/SP |
| Outputs | 3,240 | No-grad quantized output, including row-parallel reduce-scatter |
| Overlap | 10,368 | Plain, current scaling and MXFP8 with 12 combinations of all-gather, reduce-scatter and bulk overlap |
| CublasMp | 6,912 | Fused all-gather and reduce-scatter, including NVFP4, with and without retained gathered input |
| Replay | 10,200 | Two forwards and a backward with the core and block formats, including a row-only cache |
| ReplayUB | 13,824 | Both checkpoint modes with Userbuffers |
| ReplayMp | 9,216 | Both checkpoint modes with cuBLASMp |

[blocks.py](blocks.py) loads the quantizers' Python layout and usage
methods and reads the storage field order. Separate native allocation
contracts describe packed data, padded scales and optional amax buffers.
Float8BlockScaling covers all 1D blocks or a 2D input, weight or gradient.
MXFP8BlockScaling and NVFP4BlockScaling include their distinct column layouts.
The model also exercises registered MXFP4 and NVFP4 quantizers usable by
custom recipes, including single-level NVFP4 scaling. Recipe construction,
arbitrary user factories and numerical quantizer behavior are assumptions.

Replay uses TE's recomputation contexts. The first forward runs without
grad tracking in reentrant mode and with tracking in non-reentrant mode.
Each side passes its own cache to replay unless the compiled call requests
a refresh (`miss`). A `cold` cache starts empty with `is_first_microbatch=False`.
The real kernel runs with ambient FP8 disabled to model an autocast scope
that ended after tracing. Lean checks both calls, unchanged output metadata
and absence of a new workspace on replay without refresh.

Shapes are vectors or `[s, *mid, k]` with symbolic TP/SP size. The middle
list passes through unchanged and contributes its product to flattened
dimensions. Assume legal kernel shapes, including FP4 packing, block
alignment and divisibility for sharding. The Userbuffers cases run TE's
Python gather helpers with abstract communicators. Native GEMM, casts,
buffer allocation and collectives follow shape contracts. These checks do
not verify inter-rank synchronization, contents, RNG replay or hardware support.

## Compilation guards

The generated `Python.early` and `Python.late` translate the predicates in
`Linear._compile_eager_fallback_reason` and `LinearFwdArgs.compile_unsupported_reason`.
`early_fallback` and `late_fallback` compare them with independent rules
for arbitrary Boolean flags. The six quantizer registration tests are
summarized by whether any nonempty quantizer is unregistered. A fallback
reason selects eager execution and is separate from call rejection.

`dispatch` in [extract.py](extract.py) runs `Linear.forward` with instrumented
destinations and the two real guards. Its 65,536 cases vary compilation,
registration, grad mode, input grad, FP8 output, differentiable input
return, delayed or fused weight gradients, debug, distributed weight,
manual FSDP, CPU offload, quantized input and an unregistered quantizer.
The weight requires grad in this projection. Two more bits allow either
guard to report an additional rejection.

`unsupported_uses_fallback` proves that rejection selects the eager path
and excludes the compiled op. Graph breaks are assumed to return normally.
This covers the routing decision even for guard reasons outside the
metadata model. It does not prove that every new recipe accepted by the
guards is represented in the metadata profiles. Two separate checks cover
the DelayedScaling error during compilation on an FP8-capable device and
the rejection of quantized dgrad with cuBLASMp reduce-scatter. Standard
Userbuffers returns a plain dgrad in that case.

## Connection to the implementation

[layouts.py](layouts.py) checks the operands and transpose flags of all three
GEMMs. [extract.py](extract.py) runs the checkout's Linear setup, real and
fake backward, GEMM wrapper, gradient queue and selected routing statements
on [abstract tensors](abstract.py). The `DW` projection probes the enabled
store with an empty queue or two distinct jobs and a trainable or frozen
weight. It records failure, FIFO consumption and hook dispatch. The extractor
traces separate decisions for weight, bias, input gradient and cache access
and emits
`Decisions.lean` in a temporary directory. Missing or ambiguous source
matches fail extraction. Lean checks the generated decisions against the
handwritten specifications. No generated table is checked in.

The projections include unreachable combinations. Their composition and
the mapping from Python to the model are assumptions. The proofs use
effective matrix operands, stable buffers, a fresh cache when reused and
no immediate weight write overtaking a delayed one. They assume correct
PyTorch operations and autograd, including splitting a gradient into
parameter views. The GPU tests in `tests/pytorch/test_numerics.py` and
`test_torch_compile.py` exercise actual parameter updates and compiled
execution. Hardware rounding bounds, quantization accuracy, distributed
communication, external gradient consumers and native kernels remain
outside the proof.
