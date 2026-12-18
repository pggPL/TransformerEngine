<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNormMLP gradient delivery and fake metadata

## Public constructor and dispatch

`check_admission.py` executes the checkout's `__init__` and `forward`
methods. The tests use abstract parameter allocation and initialization,
an identity preparation hook, configurable availability of communicators,
and stubs for the two operators after dispatch. The following products
are independent. Their Cartesian product is outside this check.

| Theorem | Cases | Property |
|---|---:|---|
| `Public.valid_iff_python` | 4,096 | Normalization validity, partition divisibility, requested bulk weight overlap with delay, and communicator readiness |
| `Public.backend` | 256 | Effective UB flags, cuBLASMp fallback from bulk dgrad and communicator name checks |
| `Public.public_layout` | 6,144 | All 12 activations, both norms, centered gamma, local widths, bias placement and optional returns |
| `Public.dispatch` | 1,024 | Custom-op selection versus eager fallback with FP8, grad mode, checkpoint, quantized input/output, manual FSDP, CPU offloading, delay, accumulation, skip flag and quantizer registration |
| `Public.workspaces` | 64 | Independent old weight visibility on eager and compiled routes with first-microbatch and FSDP2 flags |
| `Public.recipeAdmitted` | 36 | Recipe defaults, two backward overrides and compilation |

The public profile uses hidden size 64, FFN size 128 (129 in the partition
test), one or two ranks and 16 input tokens. It tests a bad normalization
name explicitly. `ValidConfig` applies to the constructor guards in
`Build`. Other blocks use valid normalization and partition sizes.
Recipe admission checks the checkout's recipe classes under standard
dataclasses and successful hardware checks. DelayedScaling is rejected
under compilation. Both LayerNormMLP implementations reject backward
overrides that reach them. A custom recipe stands for a supplied factory.
These checks do not execute Dynamo, the custom factory, UB initialization
or communication kernels.

## Joined training contract

`check_joined.py` executes the public constructor and dispatch for 2,048
single-rank BF16 training plans under a compile request. It checks which
parameter objects and optional outputs cross the boundary, then feeds
the observed settings into the symbolic eager value and write traces.
For the 512 plans routed to the custom operator it runs both metadata
paths, comparing their 25 slots with the independently extracted families.
Fusion and delay plans take the eager fallback and have no custom fake
claim in this theorem.

`Joined.joint` combines constructor acceptance, partition sizes, dispatch,
gradient delivery, value agreement, the scalar directional derivative
and conditional metadata agreement. `correct_iff` characterizes the two
exceptions in this product. Delayed writes require both weights trainable,
and an applied FC2 bias requires a trainable FC2 weight.

This intersection uses LayerNorm, ordinary gamma, ReLU or SwiGLU, optional
bias and separate bias return, returned normalization, either trainability
per weight, first-microbatch, independent overwrite flags, fusion, delay
and ordinary gradient presence. Checkpoint, sharding, AMP, FP8 and overlap
are off. A requested separate bias without bias parameters is a `None`
placeholder. The public dimensions are 16 tokens, hidden width 64,
FC1 width 128 or 256, and FC2 input width 128. The real-matrix law and
slot comparison are dimension-parametric at the operator boundary. This
uses the value and write contracts below, including compatible dimensions,
empty initial queue and inert hooks. The constructor and operator traces
are connected by the argument bundle. The proof does not run Dynamo.

## Fake and real operator boundaries

`correctness.py` executes the checkout's eager forward and backward
implementations on symbolic tensors and separately runs the corresponding
fake methods on `TensorSpec` inputs. Each execution uses its own saved state
and the actual context setup. `metadata` compares 25 ordered slots per
profile, comprising four outputs (including optional norm and two workspace
slots), 14 raw saves with alias labels, and seven incoming-argument gradients.
`rebuilt` proves that flattening materialized buffers and resolving aliases
against a common lookup produce equal metadata.

The 624 profiles vary normalization, three bias modes, optional returned
norm, each weight's trainability and all 12 activations with two GELU fusion
choices. `Profile` restricts the comparison to uncentered gamma and no
checkpointing. The extractor merges equal activation profiles only after
comparing their traces. It uses dense BF16 CUDA tensors with symbolic
2-D token and feature extents, FP32 normalization statistics and a doubled
FC1 width for gated activations. It assumes native shape, dtype and stride
contracts, trainable input, norm and available bias parameters, ordinary
immediate weight gradients, and no AMP, FP8, debug or distributed execution.
The compared fields are presence, shape, layout, dtype, device and saved
alias labels. The returned FC2 bias is a public wrapper identity.

Metadata equality alone permits the [missing FC2 bias gradient](README.md)
in both implementations. For a separate FP8 current-scaling counterexample
with FP32 weights and BF16 autocast, see the
[shared fake weight analysis](../NormLinear/CORRECTNESS.md).

## Quantized operators and caches

`check_quantized.py` runs the public module twice with independently
initialized inputs. The custom-op stub routes one call through the
implementation and the other through TensorSpec functions. Each trace
checks 39 slots by adding the 14 restored tensors to the raw 25.
The profile has 128 tokens, 256 hidden features and 384 FFN features
after activation, on one rank. It uses BF16 arithmetic and no overlap.

* `Quantized.metadata` covers 896 cases with current scaling, four
  Float8BlockScaling layouts, MXFP8 and NVFP4. It varies grad mode,
  LayerNorm/RMSNorm, ReLU/SwiGLU, returned norm, applied bias and each
  weight's trainability. These profiles have BF16 inputs and parameters,
  no cache and non-TN support. `products` checks the 448 training traces
  against the effective matrix products, including which operands are
  quantized before each GEMM and which are reduced for bias gradients.
* `operands` covers 512 CurrentScaling profiles with LayerNorm, ReLU,
  returned norm, bias, both weights trainable, independent FP32 input
  and parameter flags, grad mode, non-TN support, FSDP2, microbatch
  markers and independent old cache entries. It checks which weights
  reach forward and input-gradient GEMMs and the two final cache entries.
  `refresh_reuse` composes a refresh with a later hit for fixed weights.
* `cache_iff` characterizes all 88 mismatches in those 512 cases.
  FP32 parameters expose a fresh quantized weight with logical FP32
  on the implementation path and BF16 on the fake path. This happens
  outside FSDP2 on a cache miss, a first microbatch, or a training
  call without caching. `physical_layout` preserves agreement after
  erasing only the logical quantized dtype. See the [GPU reproducer](../NormLinear/CORRECTNESS.md).

The proof assumes native allocation contracts from `abstract.py` and
`blocks.py`, value-preserving high-precision casts, deterministic
quantizers interpreted as effective real matrices, valid old entries,
and identity autograd storage. FSDP2 varies the module flag and local
workspace policy only. The proof does not differentiate quantization,
model stochastic rounding, execute distributed sharding or check
numerical errors on hardware.

## FSDP2 and autocast

`check_sharding.py` traces the same 39 slots in 2,048 single-rank
training profiles with no cache or checkpoint. It varies FSDP2,
CurrentScaling versus ordinary BF16 computation, non-TN support, FP32
weights and inputs independently, LayerNorm/RMSNorm, ReLU/SwiGLU, bias,
returned norm and both weight trainability flags. It uses the public
module with an identity preparation hook and the local FSDP2 flag.

* `Sharding.lifespan` checks the order, identity and quantization of
  both dgrad weight operands, including fresh quantization and cache
  clearing under FSDP2.
* `failed_iff` identifies 256 profiles. FSDP2 with FP32 weights and BF16
  computation outside FP8 drops the cast weights, since neither aliases
  the original parameter. Backward has no quantizer to recreate the
  missing FC2 weight. The checkout's GEMM unwrap raises before any
  gradient is returned. The fake method still predicts gradients.
* `backwards` compares gradients on every successful path. `agree_iff`
  shows that the only other mismatch is the logical CurrentScaling dtype
  with unsharded FP32 weights.

The [FSDP2 reproducer](../NormLinear/CORRECTNESS.md) uses public
`fully_shard` and includes LayerNormMLP. After a runtime fix, check
successful recovery of both cast weights and retain the metadata control.

## Manual FSDP and activation shapes

`check_manual.py` executes `prepare_te_modules_for_fsdp` for a nested
wrapper, the public constructor and eager module, the [shared scatter
helpers](../NormLinear/check_manual.py) and the start of backward.
The first saved activation reaches either the FC2 weight-gradient GEMM
or the activation derivative. The trace stops at this boundary. In this
checkout the gather in `_layernorm_mlp_backward_impl` is commented out.

`Manual.shapes` covers 256 BF16 training profiles. The flags select
manual sharding, one or two ranks, checkpointing, trainability of each
weight, a returned norm, LayerNorm or RMSNorm and ReLU or SwiGLU. The
group and wrapper traversal come from a mock FSDP state registry.
Tensor splitting uses the source rank-zero chunk and preserves aliases
when replacing tensor data. The numerical kernels follow the same shape
contracts as the other BF16 tests. Inputs are 16 by 16, FFN width 16,
with bias off and no other parallelism. The norm parameters are frozen
exactly when both FC weights are frozen. The profile assumes that the
wrapper accepts the chosen combination of trainable weights. Real
wrappers can restrict mixed trainability.

* `returned_iff` shows when the requested normalization output loses
  its two-dimensional shape. This requires manual sharding, no
  checkpoint and a trainable FC1. The forward scatter changes data
  shared with the returned tensor.
* `operand_iff` shows that every manually sharded profile without
  checkpointing sends a flat chunk to the first saved-activation consumer,
  even when no norm is returned. Both failures also occur on one rank.

A single-rank reproducer on an RTX 5880 Ada uses the nested wrapper to
exercise submodule registration. On this PyTorch version wrapping the
TE layer as a direct root raises a separate FSDP state lookup error.

```python
import tempfile
import torch
import torch.distributed as dist
import transformer_engine.pytorch as te
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformer_engine.pytorch.distributed import FullyShardedDataParallel as TEFSDP

with tempfile.TemporaryDirectory() as tmp:
    dist.init_process_group("nccl", init_method="file://" + tmp + "/pg", rank=0, world_size=1)
    try:
        for aux in (True, False):
            m = te.LayerNormMLP(
                16, 16, activation="relu", bias=False, params_dtype=torch.bfloat16,
                return_layernorm_output=aux,
            )
            root = TEFSDP(torch.nn.Sequential(FSDP(m, device_id=0)), device_id=0)
            x = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            if aux:
                y, z = root(x)
                print(y.shape, z.shape)
            else:
                root(x).sum().backward()
    finally:
        dist.destroy_process_group()
```

The two output shapes were `(16, 16)` and `(256,)`. The second case
raised a GEMM dimension error on `(1, 256)` and `(16, 16)`. With
`checkpoint=True` or with PyTorch FSDP as the outer wrapper, both
outputs and the input gradient had shape `(16, 16)`. With
`m.requires_grad_(False)` and the input still trainable, the normalization
shape was correct but `y.sum().backward()` failed at the ReLU derivative
with “Shapes of both inputs must match.” Both controls succeeded again.
After fixing both paths, require the original output shape and full-size
operands.

## Checkpoint replay and delayed scaling

`check_checkpoint.py` executes the public eager forward, autograd entry
points, state snapshots and restoration, and the recomputation path. It
runs 8,192 profiles combining the 64 quantized training configurations
above with eight recipes (adding DelayedScaling), FSDP2, checkpoint and
four ambient recipe choices. The proof assumes support for the training
recipe, a fresh context and a single forward followed by its backward
without caching. The ambient choices model defaults with and without MX
support and compute capability 8.9 or 12.0, plus an explicitly disabled
CurrentScaling context. Hardware checks here select the ambient default
only. Not all profiles are physically available on the same GPU.

`Checkpoint.products` reuses the independent quantized matrix reference
after comparing the extracted traces across these choices. DelayedScaling
shares the per-tensor quantizer contract. The extractor runs the actual
autocast and delayed scale and history save/restore code on mutable cells.
A write represents new forward amax data. A forward reduction assigns a
fresh version to scale and history. The tests check CPU/CUDA RNG and
autocast state restoration, that replay sees the original values and
that the checkout drains the saved state. Native quantization, amax
reduction arithmetic and exceptions during replay are out of scope.

`restored_iff` proves that replay loses updated versions exactly for a
DelayedScaling forward with a non-delayed ambient recipe at backward.
`next_scale_iff` also accounts for unchanged numerical scales. In
`_layernorm_mlp_recompute` the final scale restore tests the recipe
**after** switching to the ambient autocast state. When this test fails,
the next call reuses the pre-forward scale.

```python
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import DelayedScaling, Float8CurrentScaling

torch.manual_seed(2)
m = te.LayerNormMLP(16, 16, activation="relu", bias=False, checkpoint=True,
                    params_dtype=torch.bfloat16)
x = torch.arange(16, dtype=torch.bfloat16, device="cuda").repeat(16, 1).requires_grad_()
with te.autocast(recipe=DelayedScaling()):
    y = m(x)
s = m.fp8_meta["scaling_fwd"].scale
old = s.clone()
with te.autocast(enabled=False, recipe=Float8CurrentScaling()):
    y.sum().backward()
print(old, s)
with te.autocast(recipe=DelayedScaling()):
    z = m(x)
```

On an RTX 5880 Ada with the same PyTorch build as the delayed-gradient
control below, the six scales changed from approximately [275.36,
6746.35, 1, 3920.96, 5397.08, 1] to all ones. The second output equaled
the first. Its maximum absolute difference from the corresponding second
output of each control was 0.00091552734375. The five controls comprised
both checkpoint choices with ordinary backward or disabled DelayedScaling
and checkpoint off with disabled CurrentScaling. All preserved the scales.
After a fix, require the post-forward versions in every delayed case and
retain the different ambient recipes.

## Tensor and sequence parallelism

`correctness_parallel.py` adds 384 training profiles with
`set_parallel_mode=True`, tensor parallelism and optional sequence
parallelism. It varies LayerNorm or RMSNorm, ReLU or SwiGLU, both flags
for returning normalization, both weight trainability flags and three
bias modes. The other assumptions of the metadata comparison apply.
The extractor sets up partitioned weights and enables an external FC2
bias addition in the applied case, as in the constructor.

`Parallel.metadata` checks all 25 raw slots. `visible` derives local
shape `[m, k]` for the output and input gradient. The optional norm
has `[m * r, k]` only when gathered under sequence parallelism.
Here `r` is the group size, `m` the local token count, `k` the hidden
size and `h` the local FFN width after activation. The Python branch
assumes multiple ranks. The shape algebra needs only a positive size.

`communication` checks the expression tree reaching both forward
GEMMs, both input-gradient GEMMs, the optional weight-gradient operands
and the norm backward that produces the returned input gradient.
`norm_input` and `adjoint` evaluate the traced communication on real
vectors. For each token block, the input to norm backward is the sum
of all shard contributions plus the local residual cotangent, or the
sum of every consumer's cotangent for a gathered norm. The adjoint law
pairs the block's output and optional norm tangents with their cotangents
and accounts for the resulting input gradient, child parameter pairings
and broadcast FC2 bias. A separately returned bias remains an identity
outside this objective.

The proof assumes exact all-gather, all-reduce and reduce-scatter, with
local adjoint contracts for the projection shard and normalization.
Under sequence parallelism only the owner reads the reduced block.
Replicated outputs count once and have consistent cotangents across
replicas. Each coordinate block has `m * k` entries. The result excludes
Userbuffers, symmetric reductions, external parameter synchronization,
timing of asynchronous operations and NCCL implementation details.

## Overlap and gathered residual counterexample

`check_overlap.py` adds 2,048 BF16 sequence-parallel training cases.
It uses LayerNorm, ReLU, no bias, both trainability flags and all choices
for returning the norm. It executes the public two-rank constructor for
the five overlap requests with initialized communicators and feeds its
effective flags into the symbolic TP/SP trace. Both cuBLASMp and ordinary
Userbuffers are modeled. Python runs the checkout's gather-buffer
helpers, gradient preprocessing, context, fake and real operators and GEMM
wrapper. The native GEMM contract models the communicated tensors and
buffer destinations. Asynchronous operations complete before reads.

`Overlap.communication_mode` checks which GEMMs launch overlap and
whether FC2 wgrad reuses the gathered cuBLASMp input or gathers again.
`metadata` checks all 25 raw slots. `matches_iff` and `drop_iff` identify
exactly when the route differs from the ordinary TP/SP reference. With
both norm return flags true, the gathered norm cotangent is lost when
the FC1 dgrad GEMM launches reduce-scatter or the FC1 wgrad GEMM overlaps
the bulk reduction. This includes cuBLASMp's bulk-dgrad fallback to
dgrad reduce-scatter. In these paths Python skips the addition before
reduce-scatter and the final addition only accepts local norm cotangents.

`norm_input_iff` and `adjoint_iff` also account for an accidentally
vanishing residual sum or pairing. `missed_dx` gives a two-rank witness
with zero projection contribution and rank zero supplying [1, −1] to
the gathered norm. With mean subtraction as the norm Jacobian (zero input,
unit gamma and epsilon one), the expected input gradient is [1, −1].
The traced gradient is zero. The witness checks both local adjoint laws.
This is a symbolic counterexample under collective contracts. The tiny
dimensions illustrate the algebra and do not claim a supported hardware
launch. A runtime fix should make all overlap routes satisfy the original
adjoint law.

## Weight updates

The extractor compares 9,216 eager traces with direct backward on the same
inputs. It runs the public forward method, autograd entry points, the
checkout's queue and `backward_dw`. It checks symbolic GEMM operands and
accumulation coefficients, observes writes to distinct buffers and checks
the returned, input, norm and delivered bias gradients on success.
`scheduling` specifies the number of queued calls, weight returns, hook
calls, writes before queue draining, and the final ordinary and
`main_grad` writes, including partial updates on failure.
`no_early_main` checks that delaying both GEMMs defers their writes.

`UpdateProfile` uses LayerNorm, ordinary gamma, returned normalization,
ReLU, SwiGLU or either GELU path, all bias modes and both checkpoint
settings. It varies trainability and overwrite flags independently per
weight, fusion, delay, first microbatch (True, False or None), and empty
versus populated ordinary weight gradients. None and False have identical
observed schedules. The trace starts with an empty queue, fresh bias
gradients and preallocated main buffers. It assumes ordinary autograd
accumulation, inert hooks, no dummy gradient flags and no concurrent
backward calls. For successful schedules, `delivered_derivative` reads
the new contribution from the destination, subtracting its old value on
accumulation, and proves the directional derivative under the
[value proof's contracts](README.md) outside the missing-bias case.
The arithmetic is over reals and ignores rounding.

## Fused accumulation error

`check_rounding.py` traces the two fused weight GEMMs for 384 profiles
with both weights trainable. It checks the destination, NT layout,
alpha and beta and extracts how each prior buffer enters the update.
The profiles vary delay, first microbatch, both overwrite flags, bias
mode, normalization, ReLU/SwiGLU and checkpoint, with BF16 parameters
and returned norm. `Rounded.coefficients` characterizes each FC, and
`delayed` matches it to the delayed producer's write mode.

`Rounded.error` applies [Linear's accumulation bound](../../Rounding.lean)
separately to each FC. After one reset followed by any number of adds,
the absolute error of each entry is bounded by the sum of the supplied
per-GEMM bounds. The reference sums exact products of the effective
operands at the GEMM boundary. The theorem assumes the same order of
writes, no later overwrite and local bounds at the actual accumulators.
It neither estimates native kernel error nor bounds error propagated
through the rest of the model.

## Derivative across microbatches

`check_batch.py` traces two inputs and output cotangents with distinct
symbols, sharing both weights, their `main_grad` buffers and a delayed
store. It compares collecting after each submission to collecting twice
at the end. Eight traces cover both orders, ReLU and SwiGLU, and
`False` and `None` on continuation. The first call uses `True`.
`Accumulation.payloads` relates the captured NT products and accumulation
flags to the per-call derivatives for the corresponding public plans.

`Accumulation.batch` uses the queue simulation below. For any nonempty
sequence of submissions and collections with no underflow and no
remaining jobs, the two final buffers paired with arbitrary weight
directions give the derivative of the sum of the forward losses. The
same pair of directions perturbs every microbatch. The `balanced` condition
checks prefix counts and the final balance. The proof derives successful
draining from those counts. The first reset discards arbitrary previous
contents. The proof uses exact products and additions, the activation
derivative contract and fixed non-weight
inputs along the curve. Since only the weights vary, the derivative of
the normalization output is zero. The public specialization uses
constant parameters between submissions, both FC weights trainable,
bias off, LayerNorm with returned norm, no checkpoint and no forced
overwrite. The result is a theorem for the extracted queue operations
under the FIFO assumptions below. The finite Python runs validate
the closure operands and schedule choices for both activations, reusing
the ReLU queue and write contract for SwiGLU.

## Two-job FIFO and interleaving

`check_fifo.py` traces the checkout's backward producer at the primitive
`Queue.put` boundary. It identifies each FC by its operands, guards
against length inspection while producing and observes the two main
write modes. The 128 profiles vary both weight flags, bias, fusion, first
microbatch and both overwrite flags. For 64 consumer profiles, three
distinguishable callbacks are available. The checkout's `backward_dw`
and `WeightGradStore.pop` execute with independent initial gradient
presence for each weight and bias. The probe checks the two callback
identities, arguments and hook count and emits each write expression.
The extraction assumes Python's unbounded `queue.Queue` contract of
appending one item and getting the oldest individual item, with positive
size before each successful get. Callback outputs are symbolic.

`Fifo.order` proves that one submission queues the requested FC2 then
FC1. `one` proves that taking two jobs using those write expressions
implements one logical batch. `fifo` refines a queue of whole batches
for any finite interleaving of backward submissions and `backward_dw`
calls, including a nonempty pending suffix and arbitrary old buffers.
`complete` proves that when each collect has a prior uncollected submission
and all submissions are collected, the final ordinary gradients, main
gradients, biases and hook count equal a fold in submission order.
This permits multiple outstanding backward calls. It relies on both
weights remaining trainable, a single delayed module, fixed bias and
fusion choices, ordinary LayerNorm and ReLU, returned norm, no checkpoint,
stable independent main buffers, inert hooks and no concurrent calls.
The additions use exact arithmetic. The theorem abstracts both weight
shapes into one additive type, for example disjoint padded coordinates.
It models the contributions at the queue boundary. A failed pop ends
the run and its partial writes are covered separately above.

### Two submissions with one frozen weight

The public `delay_wgrad_compute` description assigns the caller
responsibility for calling `backward_dw`. It specifies no maximum queue
depth. Here we call it once per backward, in submission order, after
both backwards and before any optimizer step. `one_pair_iff` shows exactly
one successful pop pair followed by failure iff one FC weight is frozen.
`misdirected` proves the first successful call writes both ordinary
gradients even though both queued jobs target the same trainable weight.
The counterexample uses matching shapes so both assignments are valid.

```python
import torch
import transformer_engine.pytorch as te

m = te.LayerNormMLP(32, 32, activation="relu", bias=False,
                    delay_wgrad_compute=True, params_dtype=torch.bfloat16)
m.fc1_weight.requires_grad_(False)
with torch.no_grad():
    m.fc1_weight.zero_()
    m.fc1_weight[:, 0].fill_(1)
    m.fc2_weight.copy_(torch.eye(32, device="cuda"))
x = torch.tensor([1] * 16 + [-1] * 16, dtype=torch.bfloat16, device="cuda")
x = x.repeat(16, 1).requires_grad_()
for factor in (1, 2):
    (factor * m(x).sum()).backward()
for _ in range(2):
    if m.need_backward_dw():
        m.backward_dw()
    print(m.fc1_weight.grad, m.fc2_weight.grad)
```

On an RTX 5880 Ada both gradients started absent. After the first call
entries [0,0] and [0,31] were (32,32) in the **frozen** FC1 and (16,16)
in FC2. The second call raised the empty-queue error. With immediate
gradients FC1 stayed absent and FC2 reached (48,48). Freezing FC2 instead
gave delayed FC1 (32,−32) and frozen FC2 (16,−16), versus immediate FC1
(48,−48) and FC2 absent. With both trainable, two successful calls gave
FC1 (48,−48) and FC2 (48,48), identical to immediate computation. The
sign change distinguishes which FC supplied each update. A fix should
preserve FIFO order while delivering only to trainable destinations.

## Delayed gradient counterexample

The public constructor documents a call to `backward_dw` when delay
is enabled and imposes no requirement to train both weights. One backward
followed by one such call is enough to reproduce the bug.

```python
import torch
import transformer_engine.pytorch as te

m = te.LayerNormMLP(
    32, 32, activation="relu", bias=False, params_dtype=torch.bfloat16,
    delay_wgrad_compute=True,
)
m.fc1_weight.requires_grad_(False)
x = torch.zeros(16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
m(x).sum().backward()
if m.need_backward_dw():
    m.backward_dw()
```

The expected result is a gradient for FC2 only. The call raises
`RuntimeError: Pop empty queue. No distributed environment detected.`
Each trainable weight queues one GEMM. `need_backward_dw` checks whether
delay is enabled, and `backward_dw` pops twice unconditionally.
`queue_fails_iff` characterizes the failure for either or both frozen
weights. Delayed training of both weights and all four immediate controls
succeeded on an RTX 5880 Ada with TE 3.1.0.dev0, PyTorch
2.16.0a0+cba4a42aa4.nv26.12, CUDA 13.5 and `NVTE_TORCH_COMPILE=0`.

`partial_write` captures the fused case with exactly one frozen weight.
The first pop writes the trainable weight's `main_grad` before the second
pop raises. The hook is skipped. A 16-case GPU control used both delay and
first-microbatch flags and all trainability combinations. It set both
BF16 buffers to 5, each input row to 16 ones followed by 16 negative ones,
FC1 to a matrix with first column one and other columns zero, and FC2 to
identity. The trainable weight's entry [0, 0] changed from 5 to 16 on the
first microbatch and to 21 on accumulation. The frozen buffer stayed at 5.
The controls checked both complete matrices.

After a runtime fix, retain the frozen-weight profiles and replace the
failure characterization with successful draining and delivery of each
requested gradient.
