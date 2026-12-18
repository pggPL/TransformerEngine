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
