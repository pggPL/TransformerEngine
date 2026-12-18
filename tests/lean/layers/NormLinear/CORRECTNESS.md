<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# LayerNormLinear correctness

## What Lean checks

`correctness.py` executes the checkout's Python on abstract tensors. It takes
the bias, residual and scheduling assignments from the constructor. The
public forward selects the compiled or eager path on a prepared module.
The compiled boundary runs each of `_layernorm_linear_forward_impl` and
`_layernorm_linear_forward_fake` separately, then the actual context setup,
saved-tensor unpacking, gradient unpacking and corresponding backward.
Eager runs both autograd methods and delayed `backward_dw()`. Boolean
assignments include redundant settings such as a trainable absent bias.

| Theorems | Scope |
| --- | --- |
| `admission` | 4,096 combinations of compile guards for local unsplit weights. Includes CPU offload, manual FSDP, opaque quantizer registration, GPU update control, fusion, delay, differentiable returned input and quantized input gradients or outputs. Models admission only for those options. |
| `slots`, `fake_slots` | 65,536 profiles per side. 3 forward slots, 8 save slots with deduplication, 8 restored slots and 5 gradients in Python order. Covers LayerNorm/RMSNorm, training/inference, input/weight/bias differentiation, optional bias and returned norm, BF16 activations, independent FP32 input and parameter casts, current-scaling FP8 with or without a transpose, both backward overrides, and absent, empty, refreshed and populated caches. |
| `parity_iff`, `cache_miss`, `flat` | Exact condition for disagreement of logical metadata, plus equality of ordered physical buffer descriptions even there. The latter counts only present data buffers. It ignores alias and absent slots. |
| `train_iff` | 65,536 eager training assignments. Symbolic values and gradient destinations, norm and input residuals, bias routing, FP8 with ordinary backward, first/later/unspecified microbatch, overwrite, accumulation, delayed writes, marker and cache creation. Includes the [frozen-weight bias regression](README.md#known-counterexample) in the plain path. FP8 preprocessing already reduces the bias. |
| `recovered`, `derivative` | For unquantized training outside the bias regression, combine immediate and deferred contributions and recover the weight increment from a fused write. The recovered gradients satisfy the same directional derivative theorem as the original eager proof. |
| `fifo` | A submission to an arbitrary pending queue has the same drained state as a logical weight and bias update. An immediate write requires an empty queue. The earlier `Joint.pop_correct` proves that one pop preserves the drained state. |

`before` is the main gradient immediately after autograd backward. The
marker may already be true for a deferred write. `main` is the state after
the required pop. `fifo` uses the main gradient at execution time. It
assumes stable parameters and buffers, additive accumulation into existing
ordinary gradients, FIFO order, and one pop per queued job. An additional
32 Python checks compare empty and populated queues, with an older job
updating the main buffer and existing weight and bias gradients recording
in-place additions.

## Mixed-precision workspace counterexample

`module/_common.py::fake_quantized_weight` predicts the activation dtype
for a newly quantized weight. Current scaling uses the parameter's dtype
as its logical type. In particular, `Quantizer.quantize` ignores the dtype
keyword in this path. With FP32 weights and BF16 activation, Lean proves
the discrepancy when FP8 creates a fresh cached workspace or training
saves an uncached quantized weight. A first microbatch refreshes the cache.
On a valid cache hit both sides refer to the existing workspace.

On an RTX 5880 Ada, the following check reached the public module cache.
The compiled call uses the registered custom op. Its output plan
reconstructs the wrapper with `TensorSpec.assemble`.

```python
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8CurrentScaling

for cls in (te.Linear, te.LayerNormLinear, te.LayerNormMLP):
    for compiled in (False, True):
        torch.manual_seed(0)
        m = cls(16, 16, device="cuda", params_dtype=torch.float32)
        f = torch.compile(m, backend="eager", fullgraph=True) if compiled else m
        for first in (True, False):
            x = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16), te.autocast(
                enabled=True, recipe=Float8CurrentScaling()
            ):
                y = f(x, is_first_microbatch=first)
            y.sum().backward()
            print(cls.__name__, compiled, first, y.dtype, x.grad.dtype,
                  [(k, v.dtype, v._data.dtype) for k, v in m._fp8_workspaces.items()])
```

| Module | Eager wrapper | Compiled wrapper |
| --- | --- | --- |
| Linear | FP32 | FP32 |
| LayerNormLinear | FP32 | BF16 |
| LayerNormMLP, both weights | FP32 | BF16 |

Both microbatches completed forward and backward. The data buffers were
`uint8`, the result and input gradient were BF16. This demonstrates a
difference in logical dtype. No numerical discrepancy was established.
An independent comparison at the forward implementation boundary with
`is_first_microbatch=None` found the same discrepancy in saved slot 1 for
LayerNormLinear and slots 3 and 9 for LayerNormMLP, counting from zero.
With BF16 parameters both sides agreed. Lean's `parity_iff` concerns
LayerNormLinear. The other two rows are runtime controls.

After a fix, keep the FP32 cases and require the fake path to satisfy the
same metadata specification as the real path. Replace `parity_iff` and
`cache_miss` with unconditional equality. After the bias regression is
fixed, remove the `fault` guard and require unconditional training equality.

## Column parallelism and the returned norm gradient

`correctness_parallel.py` traces a separate BF16 profile with trainable
norm parameters, no bias, no weight fusion, cache, overlap or delay. It
runs the real and fake forward and backward separately on one rank, on
column tensor parallelism (TP) and on column TP with sequence parallelism
(SP). Each side covers 32 settings per mode. The constructor rejects
`parallel_mode="row"` in `layernorm_linear.py` even though the argument's
docstring lists it. `row_blocked` checks that rejection.

`Parallel.metadata` covers the two outputs, eight raw save slots and five
gradients, varying both input and weight differentiation. With SP, each
rank contributes `m` rows, the GEMMs operate on `m*p` rows, and the norm
backward and returned input gradient have `m` rows. The returned norm
has `m*p` rows only when the gather is requested with SP.
`Parallel.synchronization` checks launch and wait order down to the
`torch.distributed` calls, including the second gather for weight backward.

The three `*_values_iff` theorems specialize to both gradients requested.
They compare projections, local weight gradients, gradients entering norm
backward and the resulting input gradients. They assume the usual GEMM
contracts, rank-local normalization with a fixed pullback and sum
reductions. Each rank supplies one weight shard and one output gradient.
The TP-only case assumes replicated inputs. For SP, `Order` is the bijection
from rank and local row to gathered row, shared by every collective.
`gather_adjoint` proves that summing over ranks and scattering is the
adjoint of gathering the norm output, including its replication. The
multi-rank claims are symbolic and do not test NCCL on multiple GPUs.

### Known missing gradient

With both `return_layernorm_output` and `return_layernorm_output_gathered`
enabled, `_layernorm_linear_backward_impl` skips the addition of
`grad_ln_out`. For SP the missing contribution is the reduce-scatter of
the gathered output's gradient. Without SP it is the local gradient.
The full trace agrees with the reference precisely when that omitted
contribution vanishes or the two flags are not both enabled.
The constructor keeps the gathered flag whenever the norm is returned.
Its public docstring gives SP as an example and imposes no requirement to
enable SP. No communication occurs with the default `parallel_mode=None`.

```python
import torch
import transformer_engine.pytorch as te

m = te.LayerNormLinear(16, 16, device="cuda", params_dtype=torch.bfloat16,
                       return_layernorm_output=True, return_layernorm_output_gathered=True)
x = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
y, z = m(x)
(0 * y.sum() + z.sum()).backward()
print(m.layer_norm_bias.grad)
```

The LayerNorm shift gradient is the sum of incoming norm gradients over
rows. `single_beta` proves the observed and expected reductions. On an RTX
5880 Ada the vector of shape `(16,)` contained all zeros. Every entry
should be 16. The result was the same after wrapping the module with
`torch.compile(m, backend="eager", fullgraph=True)`. The controls with
`return_layernorm_output_gathered=False` or with `te.LayerNormMLP`
produced all 16s in both modes. After a fix, keep the reference and the
nonzero upstream gradient, require unconditional trace equality, and
expect all 16s on both sides of `single_beta`.

## Combined training theorem

`NormLinearJoint.certified_iff` quantifies over one request, input,
weight, incoming gradients, existing main buffer and child contracts.
`check_joint.py` obtains values and metadata from the **same execution**
of the full constructor, public forward, selected backward and optional
`backward_dw()`. The 8,192 assignments cover both norms, returned local
norm, optional applied bias and its trainability, input and weight
differentiation, current-scaling FP8 or plain BF16, compile request,
fusion, delay, overwrite, and the first, later or unspecified microbatch.
When both microbatch flags are set the first flag takes precedence.

For an admitted request, `Certified` combines the following conclusions.

- The observed API dispatch agrees with the admission theorem.
  Fusion or delay selects eager execution even on a compile request.
- All 24 boundary slots match the reference at the same dimensions
  as the value expressions. This includes absent raw weight or bias
  gradients when a side effect delivers them. If a custom op was
  selected, both the independent implementation trace and the fake
  trace agree with that observation.
- Values and gradient destinations agree with the state specification.
  Draining an arbitrary previous FIFO after this submission gives
  the logical update, assuming no outstanding work for an immediate
  write. For plain precision the recovered gradient is a directional
  derivative under the normalization contract and frozen directions.

Within this joint domain the conjunction holds exactly outside the
plain trainable-bias, frozen-weight case. `witnesses` supplies both
successful paths and an admitted failure under the same child contracts.
The joint result uses an initially empty cache, trainable normalization
parameters, BF16 parameters and activations, no transpose storage,
no returned input or bias, no zero-centering, no override and one rank.
The additional axes below have separate proofs.

### Accumulated weight gradient

`NormLinearJoint.main_grad_error` uses the extracted `step` for a fused
first microbatch and any finite list of later ones. An immediate write
requires an empty FIFO. With delayed writes, the proof drains earlier
work in order before applying the first overwrite and later additions.
The result bounds each entry's error against the exact sum of weight
gradients on the operands passed to GEMM, including the input and
gradient quantization maps when selected. The bound is the sum of the
supplied per-call error budgets. It does not bound the quantization
error relative to ordinary BF16 training.

`NormRounding.error` uses Linear's `Joint.main_grad_error`. It builds a
valid sequence of weight updates from the two GEMM operands. Other
fields of the auxiliary Linear requests are unused by this projection.
The proof checks the extracted reset and accumulation expressions,
without requiring exact GEMMs or exact fused additions.

## Public constructor and dispatch

`check_admission.py` executes the full Python `__init__` with abstract
allocations and base class services. `valid_iff_python` compares the
independent `ValidConfig` with its observed acceptance and the recipe
policy from Linear. It keeps `ModelScope` explicit because selecting a
precision for a recipe that lacks one lies outside these calls.

- The constructor check ranges over 19 Boolean choices, including
  invalid modes and normalization names, delayed writes with bulk
  overlap, userbuffer readiness, missing names, indivisible dimensions,
  malformed splits and splitting a quantized parameter. It checks shapes
  and partition sizes on success. Representatives use 16 input features,
  15 or 16 outputs, group size 1 or 2 and zero or two named splits.
  The first split has 7 or 8 rows. The primary-weight flag covers the
  constructor guard, with abstract FP8 metadata initialization.
- `transport_correct`, `dispatch_correct` and `arguments_correct` follow
  the constructed module to its public call boundary. These three
  separate projections check effective TP/SP flags and cuBLASMp
  overrides, eager fallback and cache attachment including FSDP2 and
  GPU update controls, and tensor identities and return routing. The
  wrapper returns an empty bias tensor when requested without bias.
- `public_training` constructs the module, substitutes symbolic
  parameters for the allocated shapes and reruns the public eager
  path, including backward and delayed writes. Its 65,536 assignments
  give the same training function as `train_iff`. The construction
  proof directly supplies admission for those local configurations.

The base module's preparation, device, initialization callbacks,
quantizer provisioning and userbuffer registry are contracts. The
recipe policy uses Linear's recipe constructors and support checks
under its capability and validation assumptions. The axes above do
not form a single Cartesian-product execution proof.

## FP8 values across microbatches

`check_quantized.py` independently traces the full constructor, public
forward, eager or custom op, backward and delayed flush. In 16,384
assignments with current scaling, BF16 parameters, trainable applied
bias and trainable norm, `NormLinearFP8.values_iff` checks the carrier
of every gradient, the exact computation with arbitrary quantization
maps and the published workspace. Both cache hits and misses are
included. A hit uses the previous matrix even if the caller changed the
weight. The high-precision override reads the original weight and norm
output in backward. The dequantized override uses the effective values
of the quantized operands. Both use the incoming gradient directly.
The residual path uses the ordinary addition contract, with
zero-centered gamma off and the optional RMSNorm add kernel disabled.
Custom-op execution invokes the Python implementations and context
setup directly. Registration and compilation are separate checks.

`refresh_and_accumulate` proves by induction that a fused first step and
any finite list of later steps use the first quantized matrix throughout
and produce the sum of all weight contributions. It feeds the returned
workspace and final main gradient into the next call. The overwrite
flag is off and pending writes are drained between calls. Claiming
agreement with fresh quantization at every step additionally requires
the quantized weight to remain stable.

### Frozen-weight bias with backward overrides

Within this FP8 profile the result agrees exactly when the weight
requires a gradient or no override is selected. With frozen weights,
normal FP8 already computes the bias reduction. Both overrides disable
that reduction and the frozen weight skips the GEMM that would supply it.
In the [plain reproducer](README.md#known-counterexample), use BF16
inputs and parameters, 16 rows and 16 features and wrap the forward in
`te.autocast(enabled=True, recipe=Float8CurrentScaling(backward_override=mode))`.
On the RTX 5880 Ada, the bias gradient of `y.sum()` was a vector of 16s
with `mode=None` and `None` with either `"high_precision"` or
`"dequantized"`. After a fix require unconditional `values_iff` equality
and retain both overrides.

## FSDP2 and mixed dtype backward

[Attention](ATTENTION.md) composes the FSDP2 metadata and failure
criterion with the extracted pre-normalized MHA input projection for
self and cross attention. It also covers mixed-precision cache and
saved-weight metadata without sharding.

`check_sharding.py` uses FSDP2's contract that full unquantized parameters
are available at the Python call, with `is_fsdp2=True`. The 2,048
assignments per side vary input and parameter casts, norm kind, FP8,
transpose support, differentiation of input, weight and bias, returned
norm and both backward overrides. The bias is present. The fake and
implementation paths run independently. `real_result` and `fake_result`
check 19 output, save and restored slots and the five gradients.
The outer option represents backward success. The failure case requires
the actual exception from `general_gemm` on a missing dgrad operand.
`lifespan` checks FP8 weight creation, recreation in backward, dgrad
dispatch and columnwise cache clearing in order. `input_gradient_weight`
checks the effective matrix passed to dgrad.

Under the GEMM and normalization contracts, `agree_iff` isolates a
failure when weights are FP32, activation dtype is BF16 and FP8 is off.
The implementation drops the cast workspace in forward. No weight
quantizer is available in backward, so dgrad receives `None`.
This happens even when only normalization parameters require gradients.
The fake backward still predicts tensor results. The model assumes
successful native execution for present operands, including mixed
dtypes. It does not assert compiler support for wrapping a sharded
module, actual FSDP communication or numerical accuracy under casting.

The following one-rank eager example ran on an RTX 5880 Ada with
PyTorch 2.16.0a0+cba4a42aa4.nv26.12. Run in a fresh process.

```python
import tempfile
import torch
import torch.distributed as dist
import transformer_engine.pytorch as te
from torch.distributed.fsdp import fully_shard

torch.cuda.set_device(0)
with tempfile.TemporaryDirectory() as tmp:
    dist.init_process_group("nccl", init_method=f"file://{tmp}/store", rank=0, world_size=1)
    try:
        m = te.LayerNormLinear(16, 16, device="cuda", params_dtype=torch.float32)
        fully_shard(m)
        x = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        y.sum().backward()
    finally:
        dist.destroy_process_group()
```

Forward returned BF16 shape `(16, 16)`. Backward should return a BF16
input gradient of the same shape. It raised `RuntimeError` with
`GEMM requested the columnwise representation, but it is unavailable.`
`te.LayerNormMLP(16, 16)` reproduced the failure. The same calls using
`te.Linear`, removing sharding or using BF16 parameters all completed
both passes. After a fix, require the actual backward to succeed and
compare all gradient slots unconditionally. If the fix retains the
cast weight, update the slot policy accordingly.

## Userbuffers and cuBLASMp

`check_overlap.py` traces 512 settings per side from the constructor
through column TP with SP. They vary norm kind, returned local norm,
plain BF16 or current-scaling FP8, trainable or frozen weight, forward
all-gather, direct dgrad reduce-scatter, either bulk overlap and backend.
The input requires gradients. Bias, backward overrides, quantized user
outputs and user gradients, the gathered residual, transpose storage,
fusion and delay are off. `metadata` checks both outputs, eight saved
slots and five gradients against a common reference. `gathering` and
`reduction` check the chosen collective launches, including fallback
from bulk dgrad to direct reduce-scatter on cuBLASMp.

`values_iff` compares the projection, local norm, gradient entering
normalization, input gradient and weight gradient against the all-rank
sum. It assumes rank-local norm and pullback, compatible tensor
quantization maps, GEMM and collective contracts, initialized buffers
with matching capacities and dtypes, successful communication and
contiguous rank chunks. The quantized GEMMs model effective values.
This trace checks launches and dataflow, with no claim about stream
ordering or performance.

### Frozen-weight bulk overlap counterexample

`no_reduction_iff` shows that the dgrad reduce-scatter is absent exactly
when the weight is frozen, `ub_bulk_wgrad=True`,
`ub_overlap_rs_dgrad=False` and cuBLASMp is off. The constructor accepts
these flags. The narrower Linear proof matrix restricts bulk wgrad to
both gradients being requested. This case is outside that matrix.
The implementation takes a local chunk of the dgrad buffer. The weight
GEMM that would launch the reduction is skipped. The buffer contract
reflects `CommOverlap::get_buffer` in
`csrc/extensions/comm_gemm_overlap.cpp`, where the local chunk is a
rank-offset view of storage. The extractor records reduction only at
the GEMM or collective that performs it.

`two_ranks` uses one row, one input and one output feature per rank,
ones for weights and upstream gradients and no residual or other
overlap. The gradient delivered to normalization is 1 instead of 2.
This is a symbolic witness under the stated buffer contract.
It is independent of the normalization pullback and makes no claim
about a one-feature CUDA kernel or a multi-GPU reproduction. Equal
metadata alone cannot exclude this omission. After a fix, require
exactly one reduction on every route and unconditional value equality.

The constructor of `te.Linear` accepts this combination too.
`initialize_ub` in `module/base.py` documents the default
`fc1_wgrad` bulk reduce-scatter communicator, a matching bulk
`fc1_dgrad` configuration and `with_cublasmp=False`. Use a valid
`fc1` buffer name, `parallel_mode="column"` and
`sequence_parallel=True` with an actual TP group. Delay is off.
The public constructors and forward checks do not require a trainable
weight here. The restriction on requesting both gradients belongs to
the narrower Linear proof matrix. The overlap arguments are not
individually documented by the layer docstrings, so these checks
establish source acceptance under those communication assumptions.

The same extractor runs the separate `te.Linear` constructor, eager
autograd, custom implementation and fake path over 128 settings per
route. `linear_routes` compares reductions with LayerNormLinear.
`linear_values_iff` and `linear_eager` compare the forward result, input
gradient and optional weight gradient. `linear_counterexample` proves
that Linear returns the same unreduced 1 in place of 2 directly as its
input gradient. This is separate from the missing bias reduction.
After a fix in either module, preserve each path's arithmetic reference.

## Recompute and block recipes

`check_replay.py` runs the constructor, two calls inside the actual
`activation_recompute_forward` contexts and the recompute backward.
The same module passes its published workspace from one call to the
next. An optional earlier no-grad call with `is_first_microbatch=True`
primes the cache. A reentrant original call disables gradient tracking.
The public wrapper routes to the custom op on both passes. The real and
fake runs use separate instances and execute the Python setup and
unpacking independently.

Each side covers 14,336 assignments. The 14 choices are current scaling
and the 13 block recipes in Linear's `blocks.py`, including MXFP8, MXFP4
and NVFP4 variants. Ten flags vary the kind of norm and its return, weight
training, cache use, first or later microbatch, priming, reentrancy,
non-TN support and backward precision. Input gradients are requested,
bias and parallelism are off, and parameters and activations are BF16.
The dimensions represent compatible, aligned sizes. Initialization,
recipe availability and base metadata restoration are assumed. The
first forward's checkpoint storage and the PyTorch checkpoint engine
are outside this comparison.

The extractor compares each quantized slot's shape, strides, dtype,
device, role and ordered physical buffers with a separately allocated
format from Linear's layout contracts. It rejects unrecognized or
ambiguous layouts. Lean's `real_result` and `fake_result` check the
three outputs of each pass, eight saves and five gradients. The
`native` table instantiates the format symbols for each recipe.
This concerns metadata under the allocation contracts, with no claim
about the numeric values after stochastic rounding.

`primary` covers another 14,336 assignments per side with the same
recipes. It substitutes an already quantized weight, provisioned for
both GEMM directions, into the constructed module. It checks outputs,
eight saved slots and five gradients during training. Both saved
weight references alias the parameter and no new cache is published.
For inference there are no saves or gradients. In that case the
quantized-output request is included for all recipes except MXFP4 and
the three row-scaled NVFP4 variants, following Linear's output profile.
The other switches cover RMSNorm, optional local norm, weight
differentiation, first, later or unspecified microbatch, non-TN support
and backward overrides. Construction of the primary parameter itself
and native format support are assumptions.

### 2D block-weight cache counterexample

`NormLinearReplay.parity_iff` identifies the discrepancy precisely for
2D block-scaled weights, a cached later microbatch, ordinary backward
precision and either a reentrant pass or a primed cache. A previous
no-grad forward produces rowwise data. Training now requests both
directions. The implementation rejects that workspace and creates a
replacement. The fake path assumes that columnwise buffers can be
reconstructed and keeps the original workspace. On a reentrant replay
`alias_divergence` proves that saved weight slot 1 aliases the new
output in the implementation and the old input in the fake path.
`warm_divergence` checks the extra output on the first tracked pass.

This smaller CPU check ran with the real storage class and no kernels.

```python
import torch
from transformer_engine.pytorch.dtype import DType
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
from transformer_engine.pytorch.dynamo.tensor_spec import TensorSpec, to_tensor_spec
from transformer_engine.pytorch.module._common import fake_workspace_valid
from transformer_engine.pytorch.module.base import _is_weight_workspace_valid

q = Float8BlockQuantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=2)
ws = TensorSpec((128, 128), torch.bfloat16, q, device=torch.device("cpu")).create_tensor()
q.set_usage(columnwise=True)
print(_is_weight_workspace_valid(ws, q), fake_workspace_valid(to_tensor_spec(ws), q))
```

The check printed `False True`. Both validators returned false for a
row-only 1D weight and true for a 2D weight with both buffers.
This establishes a disagreement at the workspace decision. No GPU
execution or compiler failure is claimed for block scaling. After
reconciling cache validity, use one policy for both proofs and require
unconditional parity.

## Split parameters in Linear and LayerNormLinear

`check_split.py` runs both Python constructors, public eager forward,
`noop_cat`, `_NoopCatFunc`, backward and optional `backward_dw()`.
The 1,024 assignments vary the layer, ordinary BF16 or current-scaling
FP8, unsplit weights or two groups of 7 and 9 rows, contiguous shared
storage or separate allocations, independent training of each part,
fusion, delay, first or later microbatch and preexisting gradients.
Each leaf starts with a correctly sized `main_grad`. The inputs require
gradients. Bias is off, the two feature sizes are 16, and the number
of rows is symbolic. The probes supply the ordinary PyTorch contracts
for views, copies, autograd delivery and parameter accumulation.

`NormLinearSplit.correct_iff` checks the gradient sent to each leaf,
the main buffer, whether a write was queued and whether concatenation
reuses storage. A slice is represented in the original row coordinates
with zeros outside its range. `partition` shows that both slices sum to
the full matrix. The reference uses the ordinary or quantized GEMM
operands and assumes exact GEMMs and additions.

### Split weights lose the main buffer

`lookup` identifies the failure exactly when a weight is split, fusion
is enabled and at least one leaf needs gradients. Both public docstrings
require a preallocated `main_grad` on the weights. Supplying this on
every parameter still leaves the temporary tensor made by `noop_cat`
without that Python attribute. Both constructors accept this combination.

```python
import torch
import transformer_engine.pytorch as te

m = te.LayerNormLinear(
    16, 16, bias=False, params_dtype=torch.bfloat16,
    parameters_split={"left": 7, "right": 9}, fuse_wgrad_accumulation=True,
)
m.left_weight.requires_grad_(False)
for w in (m.left_weight, m.right_weight):
    w.main_grad = torch.zeros_like(w)
x = torch.arange(16, device="cuda", dtype=torch.bfloat16).repeat(16, 1).requires_grad_()
m(x, is_first_microbatch=False).sum().backward()
```

On an RTX 5880 Ada this failed with `AttributeError: 'Tensor' object has
no attribute 'main_grad'` in both layers, with immediate and delayed
writes, for views and for copies. The same failure occurred for two
equal trainable parts. With fusion off, calling `backward_dw()` when
delayed, the right gradient at [0, 1] was −22.5 for LayerNormLinear
and 16 for Linear. Those values also appeared in the unsplit fused
buffer. With both parts frozen the fused runs completed. These are
eager observations. After a fix, check writes to both leaf buffers
or the documented rejection of unsupported combinations.

## Manual FSDP and the returned norm

`check_manual.py` traces the public eager forward and backward,
including `_fsdp_targets`, both scatter and gather helpers, the
partition sizes and restoration of saved shapes. It checks BF16
16×16 activations and weights with gradients for the input, no bias,
no tensor parallelism and no quantization. The 32 assignments vary
LayerNorm or RMSNorm, whether to return the norm, effective training
or freezing of all parameters, the manual group and one or two ranks.
The model uses rank zero and assumes dense tensors, exact collective
sizes, autograd delivery of a gradient matching the auxiliary output,
and ordinary tensor data assignment.

`NormLinearManual.observation` checks the returned shape and backward
outcome. `shape_iff` and `backward_iff` separate two failures that
require both the manual group and the returned norm.

- With trainable weights, scatter changes the returned tensor itself.
  Its shape becomes [256] on one rank or [128] on two ranks. Even if
  the loss uses only the main result, autograd supplies a vector to
  the residual addition, which expects a matrix.
- With frozen weights, the norm stays 16×16. Scatter receives an
  absent save, but setup keeps the returned tensor for gather.
  Backward raises `FSDP buffer and shape presence must agree.`

These failures also occurred on an RTX 5880 Ada with a one-rank NCCL
group. Run each case in a fresh process with a group already initialized.

```python
import torch
import transformer_engine.pytorch as te
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformer_engine.pytorch.distributed import FullyShardedDataParallel as TEFSDP

m = te.LayerNormLinear(
    16, 16, bias=False, params_dtype=torch.bfloat16, return_layernorm_output=True
)
# Use m.requires_grad_(False) here for the second case.
inner = FSDP(m, device_id=0, use_orig_params=True)
model = TEFSDP(
    torch.nn.Sequential(inner), device_id=0, use_orig_params=True
)
x = torch.arange(16, device="cuda", dtype=torch.bfloat16).repeat(16, 1).requires_grad_()
y, z = model(x)
print(z.shape)
y.sum().backward()
```

The trainable case printed `torch.Size([256])` and the error identified
sizes 16 and 256 at dimension 1. Freezing only the projection weight
still gave an effective trainable weight inside this wrapper. Controls
without wrapping or without the auxiliary output completed backward.
The proof starts at the injected group and assumes those effective
trainability flags. It does not model FSDP's distributed parameter
management or establish a two-GPU runtime result. After a fix, require
the unsharded auxiliary shape and successful backward in both cases.

## DistributedWeight callback on delayed writes

Linear's [scheduling theorem](../../Policy.lean) for extracted backward
decisions gives `finalize = now && dist` and `now = dw && !delay`.
The extractor checks callbacks through `backward_dw()`. Consequently
a delayed weight gradient misses finalization even after the flush.
`Joint.Valid.safe` requires `dist = false` in the ordinary update
proof. A distributed weight can require a separate reduction and can
consume a gradient in its callback. The ordinary update contract cannot
account for that by simply accepting a local GEMM result.

The following runtime probe uses the documented
[`DistributedWeight` protocol](../../../../transformer_engine/pytorch/distributed_weight.py).
It postprocesses a local gradient by doubling it. This models a callback
whose result is observable, without an external weight-parallel library.

```python
import torch
import transformer_engine.pytorch as te
from transformer_engine.pytorch.distributed_weight import DistributedWeight

def probe(layer, delay, fuse):
    m = layer(16, 16, bias=False, params_dtype=torch.bfloat16,
              delay_wgrad_compute=delay, fuse_wgrad_accumulation=fuse)
    w = m.weight
    w.main_grad = torch.zeros_like(w)
    scratch = torch.zeros_like(w)
    calls = []

    def finish(g):
        calls.append("finalize")
        if fuse:
            w.main_grad.copy_(2 * g)
            return None
        return 2 * g

    w.is_distributed_weight = True
    w.materialize_group_for_forward = lambda: w.detach()
    w.materialize_group_for_backward = lambda: w.detach()
    w.grad_buffer = lambda: scratch
    w.finalize_group_grads = finish
    assert isinstance(w, DistributedWeight)
    x = torch.arange(16, device="cuda", dtype=torch.bfloat16).repeat(16, 1).requires_grad_()
    m(x).sum().backward()
    if delay:
        m.backward_dw()
    return calls, (w.main_grad if fuse else w.grad)[0, 1].item()

for layer in (te.Linear, te.LayerNormLinear):
    for delay in (False, True):
        for fuse in (False, True):
            print(layer.__name__, delay, fuse, probe(layer, delay, fuse))
```

On an RTX 5880 Ada both classes called the finalizer exactly once for
immediate writes and zero times for delayed writes. For this protocol,
the delayed results should match the immediate ones.

| Layer | Immediate, either fusion setting | Delayed | Delayed and fused |
|---|---:|---:|---:|
| `te.Linear` | 32 | 16 | 0 |
| `te.LayerNormLinear` | −45 | −22.5 | 0 |

Both classes accepted the settings. GroupedLinear separately rejects
delay with distributed weights. The LayerNormLinear observation here
is a runtime check outside the local weight theorem.

## Comparison with Linear

The axes in [LinearConfig](../../LinearConfig.lean) provide a checklist.
The combined theorem above has a smaller domain than those blocks.

| Scope | Status for LayerNormLinear |
|---|---|
| Source-backed | Joint admission, routing, values, derivatives, metadata and gradient accumulation on the local domain. Separate projections check column TP/SP, overlap, FSDP2, manual FSDP, split updates, overrides, replay, warm caches and block formats. |
| Inapplicable | The constructor rejects row parallelism. This module has no Linear `save_original_input` option. |
| Counterexamples | Frozen-weight bias, gathered residual, bulk wgrad overlap, mixed-dtype workspace, mixed-dtype FSDP2, 2D cache replacement, split-weight fusion and manual FSDP have separate failure criteria above. |
| Limits | The 18-recipe admission check does not imply execution for each recipe. The block-layout comparison needs concrete storage contracts and covers 14 recipes. Retained communicators, offload and arbitrary combinations of these axes are outside the joint proof. |

## Contracts and limits

The values proof uses real-valued GEMMs and reductions under
`Joint.TexContracts`, the normalization and fused-add contracts in
`NormLinearSpec.lean`, and arbitrary per-role FP8 quantization maps.
A quantized norm is assumed to apply the input map to its ordinary output.
There is no derivative claim for FP8. The only rounding bound concerns
the accumulation described above. The `train_iff`
trace assumes BF16 parameters and main buffer, a previously false marker,
an empty initial cache, and trainable normalization parameters. The
metadata comparison uses ready local 2D matrices of compatible nonzero
sizes, trainable norm parameters, contiguous BF16 upstream gradients,
fresh dense native outputs, FP32 normalization statistics and the per-tensor
FP8 layout contract in `abstract.py`. The native quantizer is assumed to preserve the input's
logical dtype, as observed in the GPU check. The fake layouts come from `TensorSpec.inner_names` and
`create_inner_tensors`. Strides default to contiguous for these proxies.
Aliases are dedup labels and object identity. No claim concerns arbitrary
views, allocator addresses or storage reuse.

The proof trusts extraction, module preparation, native contracts,
autograd routing and save/restore, and the wrapper around registered
operators. Outside explicit profile checks it excludes split or distributed weights, communication,
offload execution, graph capture, checkpointing, debug mode, quantized
user outputs or user input gradients, and non-current FP8 recipes.
The compiled public observation above is a separate runtime check.
