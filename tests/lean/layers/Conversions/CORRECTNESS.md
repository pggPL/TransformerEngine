<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# L2Normalization and Quantize metadata

[correctness.py](correctness.py) executes the single-operation fuser
through the [shared registration harness](../Norms/FUSER.md).
The [value proofs](README.md) give the arithmetic and quantizer contracts.

## L2Normalization

`L2Checks.dispatch` proves an independent metadata specification for eager,
compiled fallback and real and fake operators registered for forward,
backward or both. `same_metadata` compares the two full registrations.
The real trace executes the `jit.py` Python bodies on shape and dtype
proxies. The fake trace executes both registered fake implementations.
Both use three symbolic dimensions, FP32 or BF16, training or inference,
and independently dense or quantized input and upstream gradient.

Training saves the original input or a decoded copy and a last-axis FP32
reciprocal norm with a singleton trailing dimension. The proof checks
the optional input gradient, absence of parameter gradients, input alias
and count of saved tensors cleared only in eager mode. `admission`
checks keyword rejection and the noncontiguous dense input guard under
compilation at argument packing, independently of the shape probes.

`effective_gradient` specializes the extracted value derivative to the
active metadata path for a dense input and an optionally decoded upstream
gradient. It assumes positive epsilon and real arithmetic. The two traces
use the same compute methods under the registration harness's argument
and result preservation checks.

## Quantize

`Quantize` has no registered custom op. The trace checks registration
absence and records output and optional gradient from eager and compile
fallback under each of 128 flag assignments, with `high_precision` and
`dequantized` as override witnesses. `QuantizeChecks.metadata` and
`fallback` prove the result under the chosen recipe contract. The two
quantizers preserve logical BF16 shape, producing fresh same-shape byte
data and a single FP32 scale with the appropriate quantizer role.
`.alias .inp` denotes the operand of the respective pass, including the
incoming cotangent on backward. The trace requires no saved tensors.

The trusted primitives include tensor operations, dispatcher and
autograd stubs, recipe state and the quantizer factory. The illustrative
two-buffer layout does not cover all formats. The theorems exclude
delayed scaling, global FP8 effects, differentiation through quantization,
offloading, multi-op fusion, numerical rounding, JIT compilation and CUDA.

## Same-class recipe changes

`QuantizeChecks.fresh_iff` characterizes a pair of gradient-enabled calls
on the same `Quantize(True, True)`, with two separate
`Float8CurrentScaling` instances. The 256 profiles cover ordinary calls
or a persistent single-op fuser, compiling on or off, power-of-two
scaling and HYBRID or E4M3 for each recipe, a high-precision second
backward override, and an optional intervening call with FP8 disabled.
[correctness_recipe.py](correctness_recipe.py) executes the recipe
dataclasses, `RecipeState` factory, quantizer constructor and dispatch
through to the `tex.quantize` arguments. It substitutes standard
dataclasses for Pydantic parsing, defaults for environment variables
and a successful hardware capability check.

Without the intervening call the next quantizer settings match the
requested recipe exactly when the power-of-two flag stays fixed and the
format either stays fixed or is irrelevant because of the override.
`stale_forward` and `stale_backward` give two counterexamples to
unconditional refresh. The proof concerns settings. An equal numeric
answer for some inputs cannot establish refresh.

For a small eager reproduction, use the same op in two separate
`te.autocast(recipe=...)` regions. Use BF16 CUDA tensors of shape
`(16, 16)` filled with 1.3 for input and upstream gradient. Switch
`use_power_2_scales` from false to true and compare the second call
to a fresh op using the second recipe. On an RTX 5880 Ada the reused
op gave 1.296875 for both dequantized output and input gradient and
the fresh op gave 1.25. With power-of-two scales throughout, switching
HYBRID to E4M3 and using a gradient of 1.375 gave 1.5 and 1.375,
respectively, for the input gradient. An intervening call without FP8
restored agreement. These observations used PyTorch 2.16.0a0+cba4a42aa4.
On that build `torch.compile(backend="eager")` with current scaling
failed on the FakeTensor data pointer, including with graph breaks
allowed. The symbolic compile flag covers Python control flow only.

## Built-in recipe profiles

[check_recipes.py](check_recipes.py) covers eleven fresh-state profiles
across DelayedScaling, Float8CurrentScaling, MXFP8BlockScaling,
Float8BlockScaling and NVFP4BlockScaling. All 132 combinations of these
profiles, three backward precision modes, compile on/off and two device
capability projections go through construction and `check_recipe_support`.
The model assumes support for the requested family, with capability
9.0 or 10.0 used to select the FP32 block-scale guard. Of these, 116
accepted combinations execute 32 forward, backward, gradient-mode and
operand-storage choices each on a logical BF16 128 by 128 input.

`QuantizePublic.valid_iff_python` gives the exact projected guard.
`slots_correct` checks the recipe-state factory's two slot descriptors,
including the direction-dependent formats, block dimensions and selected
NVFP4 row, RHT, stochastic and 4over6 settings. `routing` checks actual
selection and bypass. `recipe_values` composes both observations using
the value specification with a supplied map per descriptor. This assumes
the indicated constructor settings determine the effective map on the
given invocation, including any relevant randomness and delayed history.
The probes record quantizer constructor arguments for families other
than current scaling. They substitute symbolic tensors for allocation
and observe routing up to the device computation. The proof does not
cover the numerical action of those quantizers, recipe-state migration,
actual device availability or the layouts of all those formats.

## L2 public API

`L2Public.warmup_restores` checks the constructor's sequence and
microbatch options, CUDA availability and the JIT environment switch.
It follows both warmup functions in `jit.py`, checking six widths in
three dtypes with 15 rows (five tokens times three samples). Each
warmup draws one input and five upstream gradients. The model advances
a symbolic RNG state on each draw. Lean proves restoration on normal
return. This excludes kernel failures and the RNG algorithm itself.

`valid_iff_python` and `admission` cover 128 projected public call
configurations with an FP32, FP16 or BF16 16 by 32 input and both
dispatch choices. They check the effect of extra inputs, keywords,
grad mode, input trainability and compiled dense contiguity, including
the number saved. `matrix_derivative` relates the row gradients in the
extracted value expression to the derivative of the sum of paired
outputs over any number of rows. Perturbations act on the effective
input after any decoding.

## Outstanding backward calls

[check_overlap.py](check_overlap.py) keeps the first autograd context
alive while invoking the same `Quantize` in a separate scope. The 1,280
profiles vary FP8 and high-precision override in the first call, forward
and backward requests, packed gradient, compile flag, persistent fuser,
grad mode on subsequent calls and five schedules. The schedules are
no further call, another current-scaling call, one FP8-disabled call,
an MXFP8 call, and a disabled call followed by current scaling with
power-of-two scales. Probes use BF16 matrices of shape 128 by 128.

`QuantizeOverlap.missing_iff` characterizes a TypeError. The first
call has to request backward quantization under FP8 without override,
the gradient must be dense, and the final intervening call must have
FP8 disabled. `preserved_iff` distinguishes reuse of the first quantizer
from replacement by a different one. `gradient_iff` characterizes
agreement with the gradient in isolation, including the case where
different quantizers happen to give the same result. It takes explicit
maps for each quantizer at invocation time. The device and compilation
assumptions of the recipe profiles above apply.

A minimal eager example on the same Ada system used one BF16 CUDA
element. Start with `op = te.ops.Quantize(False, True)` and
`x = torch.ones(1, device="cuda", dtype=torch.bfloat16, requires_grad=True)`.
Call `y = op(x)` under `te.autocast` with
`Float8CurrentScaling(use_power_2_scales=False)`, then exit the scope.
Calling `y.backward(torch.full_like(x, 1.3))` gave 1.296875 after decoding
the gradient. Inserting a single `op(x.detach())` under `torch.no_grad()`
without FP8 before backward raised `'NoneType' object is not callable`
at `Quantize.op_backward`. Following that intervening call with another
under current scaling with power-of-two scales enabled gave 1.25.

## CustomRecipe factories

[check_custom.py](check_custom.py) executes 640 fresh profiles through
`CustomRecipeState`, including delayed requests, missing factory results,
current scaling and two `IdentityQuantizer` settings. It checks every
received role has empty fields. `QuantizeCustom.slots` proves that
each enabled direction on a successful call triggers one factory
invocation even if that pass ultimately skips quantization. It also
checks HYBRID delayed direction and observes the held high-precision
buffer alias for identity and fresh storage on the BF16 to FP32 cast.
`valid_iff_python` covers the rejection of a missing result and the
compile guard for active delayed requests, including a backward slot
with a dequantized override. The checks use BF16 matrices of shape
128 by 128, mocked delayed allocation and constructor calls, and
the real identity quantizer with a wrapper fixture. Arbitrary callable
effects and delayed global reductions remain outside the model.

## Combined training results

[check_training.py](check_training.py) checks 256 L2 profiles with both
input and global gradient switches, comparing their metadata to the
effective training mode for all eight registration schedules. Under the
arithmetic contract, `L2Public.training_iff` relates admission and gradient
demand on contiguous inputs to the constructor RNG state, saved count,
metadata, values, gradients and derivative of the sum over all effective
rows. This specialization uses FP32 or BF16 and positive epsilon.

For `Quantize`, the same extractor checks 1,024 public flag assignments
across supported combinations of the eleven built-in profiles. It varies
extra inputs, a keyword, grad mode, input trainability, compile flag,
direction flags, a dequantized override and both storage flags.
`QuantizeTraining.training_iff` combines successful admitted recipe
construction, an active backward and agreement of both value traces
with the same slot functions. It assumes the two nonempty overrides
have the same effect on dispatch, as checked by the fresh-state probes
above. The theorem covers a fresh invocation. The separate cache and
overlap results show what can fail when an instance is reused.

## Cache over a sequence of calls

[check_cache.py](check_cache.py) checks both slot identities, constructor
descriptors and actual kernel selection across 1,936 pairs of calls to
`Quantize(True, True)`. These cover FP8 disabled and ten non-delayed
built-in profiles, compile and persistent fuser flags, and independently
enabled dequantized overrides. The tests use immediate backward after
each forward and the same hardware projections as the recipe tests
with capability 9.0. They assume the quantizer families are available.

`QuantizeCache.retained_iff` characterizes the two-slot reuse decision
by recipe class. Under the assumption that this transition continues
to apply from a cached state, `trace` proves by induction that the
active quantizers come from the first profile in the final uninterrupted
run of that class. `fresh_iff` states exactly when the two descriptors
agree with a fresh invocation. `reset` proves that an intervening
disabled invocation suffices. `block_gradient_counterexample` shows
the stale 2D input and 1D gradient descriptors when switching to 1D
input and 2D gradient scaling. These are constructor observations.
The proof does not claim that every operand would change numerically
or that these formats are executable on the same GPU.

## Delayed scaling state

[check_delayed.py](check_delayed.py) runs 128 pairs of separate eager
autocast regions on `Quantize(True, True)`, with persistent and transient
fusers. It executes the global state manager's registration, entry,
restoration, exit and both update directions up to the fused update
kernel. The probes use histories of length two and four and verify
that the quantizer and global update see the same scale storage and
the first row of the same history after shrinking or growing. Row
tokens model copies of history entries. Slicing preserves a storage
token and both cloning and padding allocate a fresh one. The check
assumes no graph capture, distributed reduction, competing modules
or other group.

`QuantizeDelayed.history` proves resizing and history reuse.
`fresh_iff` shows that the update arguments match the requested ones
exactly when the margin and format are unchanged. In a separate eager
check on the Ada system above with BF16 ones, shape `(16,16)`, HYBRID,
history length two and `reduce_amax=False`, changing the margin from
zero to one left the forward and backward scales at 448 and 57344 for
three calls. A fresh op gave 224 and 28672. The installed recipe repr
omitted two algorithm fields held constant in this test. The Lean
extraction uses the checkout's repr and tests arguments to the
update kernel, excluding its arithmetic.

## L2 input rank

[check_rank.py](check_rank.py) executes the forward helpers on an
arbitrary-rank shape and replays 60 calls through the eager and two
registered paths. `L2Rank.saved_shape_iff` proves agreement of the saved
reciprocal-norm shape exactly for nonempty shape lists, assuming
PyTorch's last-axis reduction with `keepdim=True`. A scalar has no
last axis, but the public call accepts it. The reduction preserves
rank zero and the fake appends a singleton. `invocation_iff`
characterizes the discrepancy with both gradient switches on an
admitted call, comparing the two implementations independently
of which one the dispatcher chooses.

A CPU control with `NVTE_TORCH_COMPILE=0` ran the public operation and
backward on FP32 shapes `()`, `(1,)`, `(2,)` and `(2,1)`. The scalar
output and gradient had rank zero. Calling the actual real and fake
forward helpers showed the saved shape discrepancy only in the scalar
case.

On the Ada system above, compiling the public module with
`torch.compile(op, fullgraph=True)` and the default Inductor backend
raised a dimension-count assertion in
`transformer_engine_compile.l2normalization.default` on
`torch.ones((), device="cuda", requires_grad=True)`.
Disabling either gradient switch made the scalar call succeed.
The shape `(1,)` control succeeded through backward. The scalar worked
with `backend="aot_eager"`, saving two rank-zero tensors. The fake
forward node in a captured graph instead reported a length-one
statistic. These observations are specific to this PyTorch build.

For the L2 CPU offload guard and markers, see the
[shared normalization check](../Norms/CORRECTNESS.md#cpu-offload-markers).
