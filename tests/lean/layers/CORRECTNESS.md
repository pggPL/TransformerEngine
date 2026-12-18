<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Forward, backward and compilation coverage

Use the [Lean setup](../README.md) once. Run these CPU checks in an
isolated environment. The extractors execute source from the checkout.

```bash
bash qa/L0_lean/test.sh --correctness MHA
bash qa/L0_lean/test.sh --correctness DPA:Admission
bash qa/L0_lean/test.sh --correctness DPA MHA Transformer
bash qa/L0_lean/test.sh --correctness
TE_LEAN_CHECK_EXTRACTION=1 bash qa/L0_lean/test.sh
```

Each named suite checks its [value contract](README.md), correctness
theorems and all of its topics. A single topic such as `DPA:Admission`
checks only the named proof and its imports. Omitting names selects all
21 suites. The last command also runs the original Linear
checks, [layer composition](../Composition.lean), [memory proofs](MEMORY.md)
and optional exhaustive comparisons for symbolic decision trees.

The [public argument inventory](ARGUMENTS.md) records which parameters
enter a model and which stay fixed or external. Check signatures alone
with `python3 tests/lean/public_arguments.py`. The [admission matrix](ADMISSION.md)
compares the scope of the configuration proofs with Linear.
The [counterexample index](COUNTEREXAMPLES.md) separates public CPU and
GPU observations from helper checks and conditional results.

## Reading the results

- **Direct** compares metadata extracted from distinct real and fake
  implementations. Check the linked profile for the exact slots. Common
  fields are presence, shape, dtype, device and strides. Saved aliases,
  gradients and quantizer buffers vary by interface.
- **Child** propagates metadata through the extracted graph assuming
  compatible primitive or sublayer contracts. The wrapper has no separate
  registered fake for that path.
- **Fallback** covers a pass without a usable custom op. The check concerns
  the eager route or its agreement with the graph selected under compilation.
  An empty registration provides no evidence about a fake kernel.

A directional derivative pairs the incoming gradient with output changes
along an input and parameter direction. An adjoint proof moves that pairing
back through the operations. For an autograd graph, instantiate each child
at the saved forward state and supply its local differential and pullback.
This assumes PyTorch delivers and accumulates the edge gradients. Quantized
paths use the effective operands or the explicitly stated straight-through
rules. Rounding, mutation outside a contract and higher-order gradients need
separate arguments. A metadata match can coexist with a wrong gradient.

## Matrix

The suite links give the exact configuration axes, assumptions and source
paths. Forward theorems generally live in `<Name>.lean`. The additional
backward and metadata theorems live in `<Name>Correctness.lean`.

| Layer or suite | Forward | Backward or derivative | Metadata and limits |
| --- | --- | --- | --- |
| [Linear](../README.md) | `linear_correct`, `values_correct` | `plain_derivative`, `main_grad_sum` | Direct. [Compile](../Compile.lean) checks eight products including cache and replay. |
| [Norms](Norms/CORRECTNESS.md) | `norms_correct` | `norms_derivative`, `registered_derivative`, `training_iff` | Direct for LayerNorm and RMSNorm ops. `dispatch` covers the wrappers. `quantized_output` checks current scaling. |
| [NormLinear](NormLinear/CORRECTNESS.md) | `train_iff`, `admission` | `derivative`, `fifo` | Direct. `parity_iff` identifies the FP8 dtype exception. Frozen weight can suppress bias. |
| [NormMLP](NormMLP/CORRECTNESS.md) | `observed`, `correct_iff` | `Joined.joint`, `delivered_derivative`, `partial_write` | Direct. `metadata`, `rebuilt` cover BF16. Frozen FC2 and asymmetric delayed training have separate exceptions. |
| [Grouped](Grouped/CORRECTNESS.md) | `grouped_correct`, `GroupedRun.plain`, `GroupedRun.quantized` | `layer_derivative`, `main_grad_sum`, `minibatch_derivative` | Child. `fake_real` covers three experts with BF16 buffers. |
| [Padding](Padding/CORRECTNESS.md) | `aligned`, `round_trip`, `public_pair` | `forward_backward`, `adjoints`, `directional` | Child. `fake_real` covers pad and unpad, alias and copy. |
| [Rotary](Rotary/CORRECTNESS.md) | `frequency`, `pairing`, `public_table` | No gradient edge for the generated position tables | Child. `fake_real` also checks both grad flags. |
| [MLA](MLA/CORRECTNESS.md) | `projection_correct` | `backward_adjoint`, `real_gradients` | Child plus direct comparison of delegated Linear helpers. `delayed_unfused` is outside Linear's compiled domain. |
| [DPA](DPA/CORRECTNESS.md) | `forward_correct`, `routes` | `dispatch_adjoint` for all three backend choices. `forward_adjoint` for 15 fused layouts including reentrant replay | Child `dispatch_metadata`. Direct fused `metadata` checks 43 positions and 15 layouts, with batch two. |
| [MHA](MHA/CORRECTNESS.md) | `forward_correct`, `compiled_graph` | `backward_adjoint`, `packGrad_correct`, `TPTraining.training_iff` | Child for MHA. Direct projection comparisons cover BF16 THD with optional norm output. |
| [Delta](Delta/CORRECTNESS.md) | `forward`, `householder_order` | `Delta.Complete.layer`, `input_adjoint`, `output_adjoint` | Child. `child_metadata` covers the four local variants, layouts and final state. |
| [Sparse](Sparse/CORRECTNESS.md) | `compressor_correct`, `indexer_correct`, `dsv4_correct` | `Joint.end_to_end`, `derivative`, `parameter_derivative` | Child. `metadata` and the three slot formulas cover training with fixed discrete choices. |
| [Transformer](Transformer/CORRECTNESS.md) | `transformer_correct`, `dropPath_correct` | `transformer_backward`, `dropPath_backward`, `pullback_iff` | Child. `transformer_metadata` assumes child contracts and fixed randomness on admitted layouts. |

| Fusible ops | Forward | Backward or derivative | Metadata and limits |
| --- | --- | --- | --- |
| [Activations](Activations/CORRECTNESS.md) | `plain_correct`, `scaled_correct`, `public_correct`, `public_extra` | The four `*_derivative` families and interleaved gate `derivative` | Direct `metadata` for 13 classes and selected BackwardActivationBias fusions. Child `eager_correct` for six scaled or extra-input classes. |
| [Conversions](Conversions/CORRECTNESS.md) | `l2_correct`, `quantize_correct` | `effective_gradient` for L2. `training_iff` for L2 and Quantize covers the selected conversion | Direct `same_metadata` for L2. Quantize uses `fallback` and child contracts. |
| [CollectiveOps](CollectiveOps/CORRECTNESS.md) | `gather`, `scatter`, `reduce` | Three adjoints, with shared cotangents for AllReduce | Fallback. `metadata`, `gradient_rows` cover rank counts, layouts and aliases. |
| [Sequential](Sequential/CORRECTNESS.md) | `sequential_correct` | `sequential_adjoint`, `reverse_chain` | Child. `fake_real` composes arbitrary group lists and side channels. |
| [ShapeOps](ShapeOps/CORRECTNESS.md) | `step_correct` | `backward_derivative` | Fallback. `fake_real`, `reshape_alias` cover four ops including view and copy choices. |
| [LinearOps](LinearOps/CORRECTNESS.md) | `values` | `JointOps.training_iff`, `derivative`, `accumulation`, `repeated_overwrite` | Direct BasicLinear and Bias, child collectives in ops.Linear. `metadata` includes TP/SP. The joint proof uses a collective contract. |
| [GroupedOps](GroupedOps/CORRECTNESS.md) | `batched_correct`, `grouped_correct` | `GroupedOps.Complete.layer`, `batched_derivative`, `grouped_derivative` | Fallback. `batch_dispatch`, `group_dispatch` include three-expert metadata and write destinations. |
| [Elementwise](Elementwise/CORRECTNESS.md) | `bias_correct`, `scale_correct`, `dropout_correct`, `public_eager` | `bias_derivative`, `scale_derivative`, `dropout_derivative` | Direct Bias `metadata`. Child `eager_correct` for ConstantScale and fixed-mask Dropout. |
| [MoE](MoE/CORRECTNESS.md) | `training_correct`, `weighted_sum` | `Transport.end_to_end`, `network_derivative`, `main_gradient` | Direct `metadata` for four graph-mode EP operators in BF16. `Transport` checks MXFP8 layouts. Fused experts use child contracts. |

## Guarantees for one configuration

A combined proof checks the same configuration across several boundaries.
The following profiles connect admission, the forward result, the backward
call and the real and fake slots.

- [LayerNormLinear](NormLinear/CORRECTNESS.md#combined-training-theorem)
  uses `NormLinearJoint.certified_iff`. It includes delivery via a deferred
  job and the exceptional case of an applied bias with frozen weight.
  BF16 has a derivative under the normalization contract. Current scaling
  uses the selected quantized products. The joint proof starts with a
  cold cache on one rank.
- [LayerNormMLP](NormMLP/CORRECTNESS.md#joined-training-contract) uses
  `Joined.joint` for one-rank BF16 ReLU or SwiGLU. The 25 slots are
  compared on the custom route. Delay and fusion use eager fallback.
  An applied FC2 bias and delayed writes impose trainability conditions.
- [MultiheadAttention](MHA/CORRECTNESS.md#joint-tp-training-profile)
  uses `TPTraining.training_iff` for BF16 THD self and cross attention with
  two or three TP ranks. It checks projection metadata and a distributed
  adjoint under DPA and collective contracts. A separate [packed FP16
  profile](MHA/ATTENTION.md) supplies the observed constructor arguments,
  tensor views and cotangents to DPA on a single rank.
- [DotProductAttention](DPA/CORRECTNESS.md#joint-public-profile) uses
  `DPAProof.Joint.public_contract`. It relates admission to the value,
  adjoint and 43 metadata entries for fused FP16 cross attention in
  BSHD layout. The selected native plan and its kernel contract matter.
- [MoE](MoE/CORRECTNESS.md#joint-guarantee-and-comparison-with-linear)
  uses `Transport.end_to_end` for two transport widths and three experts
  per rank. Exact conversion gives the ordinary derivative. The quantized
  case uses a surrogate gradient.

Other combined results have different boundaries. For example, the
[normalization ops](Norms/CORRECTNESS.md#combined-training-result) check
the gradient requests and public shapes. The
[Transformer pullback](Transformer/CORRECTNESS.md#mlp-pullback-and-frozen-fc2)
instantiates the MLP's backward directly with the residual cotangent.
[Sparse attention](Sparse/CORRECTNESS.md#joint-guarantee-and-comparison-with-linear)
connects the host predicates to the values and delivered derivative under
child metadata contracts and fixed routing. The [topic matrix](ADMISSION.md)
lists the separate extensions.

## Tensor and sequence parallelism

The named suites below also compile a separate `<Name>Parallel.lean`.
These checks use collective contracts. They do not execute multiple GPUs.

- [LayerNormLinear](NormLinear/NormLinearParallel.lean) checks row rejection,
  column tensor parallelism and sequence parallelism. `metadata` compares
  real and fake slots. `synchronization` checks operation and wait order.
  The three `*_values_iff` theorems characterize when a cotangent from
  the returned normalization contributes as expected. With both return
  and gather enabled, the missing contribution must be zero for agreement.
- [LayerNormMLP](NormMLP/NormMLPParallel.lean) checks the column and row
  projections, extra normalized output and its gradient before or after
  reduction. `communication`, `metadata` and `adjoint` cover the route,
  per-rank dimensions and pairing including parameter contributions.
- [MultiheadAttention](MHA/MHAParallel.lean) checks the self and cross
  attention paths. `shapes` and `routes` relate sequence shards to the
  gathered Q/K/V rows and reductions. `input_adjoint` assumes the child
  adjoints and replicated directions where required.

## Registration boundaries

[registration.py](../registration.py) executes the four module registrations
in `dynamo/custom_op.py` with a local dispatcher and distinct tokens for
kernel results. Both the base and wrapper callbacks run for real and fake.
[Registration.forward](../Registration.lean) checks the split between user
outputs and tensors sent to context setup. `backward` checks which fields
receive the restored tensors and incoming gradients and where each result
lands in the forward argument schema. `agree` transfers equality of local
gradient slots through that scatter.

This checks single-buffer tensor slots, the tensor arm of tensor-or-quantized
inputs, and a shared scalar bundle. Python also checks every mask of returned
gradients, restoration of differing input shapes, a sparse optional-slot
example and the actual None sentinel logic, including empty BF16 and FP32
tensors. Empty complex32 is reserved. The module-specific setup callback
supplies new tokens here. For instance, [DPA](DPA/CORRECTNESS.md) separately
checks how 14 saved positions become 18 restored positions. The adapter
does not validate the contents of that transformation, subclass dispatch,
Dynamo tracing or the PyTorch dispatcher.

- [OperationFuser](Norms/FUSER.md) uses `register_custom_op` independently
  for forward and backward. `permits_iff` covers group admission and the
  frozen prefix. `payload_roundtrip` and `saved_ranges` check packing and
  slicing. The per-op profiles distinguish direct comparisons at compute
  methods from execution through registration.
- [Softmax](DPA/SOFTMAX.md) checks eight decorators, their autograd wiring
  and overwrite guards. Masked forward on a transposed input gives a stride
  counterexample at the helper boundary.
- [KV cache, FA and THD](DPA/KV.md) covers seven decorators, including
  setup and reverse conversion for THD. Cache writes have no backward.
  The selected EP graph does not call the separate prepare and dispatch
  registrations. Standalone router, permutation and ONNX helpers are outside
  this layer inventory.

## Extending coverage

The [Linear configuration proof](../README.md#configurations-of-public-linear)
checks admission against a large enumerated family, constructor projections,
parallel reductions, queue behavior, cache reuse and local rounding bounds.
Its metadata products have a separate domain. Other suites use their own
profiles. Shape agreement under a collective contract does not establish
distributed arithmetic, synchronization or all overlap and sharding choices.
The links above identify which flags, recipes, gradients, layouts and
checkpoint modes actually enter each proof.

For a new branch, update `correctness.py` to execute both implementations
independently when both exist. Keep the expected formulas in Lean. Include
returned and saved slots in order, and check gradient delivery separately
from slot geometry. Try changing an operand or a slot in an isolated copy
to confirm the proof observes that branch. Keep any counterexample's
profile after a fix and update its expected property.

For an independent topic, add `check_<topic>.py` in the layer directory.
Use lower-case words separated by underscores. For example, in DPA,
`check_admission.py` emits `ExtractedDPAAdmission.lean`. Import it from
`DPAAdmission.lean` and include `#print axioms` for the main results.
Use `DPAAdmissionSpec.lean` for shared types if needed. Each extractor
runs in a separate temporary directory. Put imports on their own lines.
The runner reads imports from generated and handwritten Lean files and
builds their local dependencies once. Choose distinct module names across
all layers. Keep the assumptions and counterexamples in the suite's
`CORRECTNESS.md`.
