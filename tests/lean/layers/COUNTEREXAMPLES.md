<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Counterexamples and boundary cases

The [correctness matrix](CORRECTNESS.md) lists the positive results.
This index separates public calls, individual helpers and conditional
proofs. Follow a link for the exact profile, expected result and controls.
Some rows identify a caller precondition. Others show a failed gradient
or metadata contract on a path that passed earlier checks.

The Lean checks run on CPU. The runtime observations below are separate
experiments. They are not prerequisites for running the proofs.

## Public calls on GPU

These observations used an RTX 5880 Ada. Each applies to the reported
configuration and build. Metadata differences alone do not establish
numerical errors.

| Layer and witness | Observation |
| --- | --- |
| [LayerNormLinear](NormLinear/README.md#known-counterexample) and [LayerNormMLP](NormMLP/README.md#known-counterexample) | With a frozen projection weight, a trainable applied bias can receive no gradient. For MLP this affects FC2. |
| [LayerNormLinear with FP8 overrides](NormLinear/CORRECTNESS.md#frozen-weight-bias-with-backward-overrides) | In the frozen-weight example the default FP8 route delivered the reduction. Both backward overrides lost it. |
| [TransformerLayer](Transformer/CORRECTNESS.md#mlp-pullback-and-frozen-fc2) | With parallel attention and a frozen FC2 weight, its trainable bias received no gradient. Both serial controls and the trainable parallel control returned 32 in every entry. |
| [DistributedWeight callback](NormLinear/CORRECTNESS.md#distributedweight-callback-on-delayed-writes) | Linear and LayerNormLinear each called the callback once for immediate writes and zero times after a delayed flush. LayerNormLinear here is a runtime observation outside its local weight theorem. |
| [Split Linear and LayerNormLinear](NormLinear/CORRECTNESS.md#split-weights-lose-the-main-buffer) | Each weight had a preallocated main gradient. The concatenated weight lacked that attribute and fused training raised, both with immediate and with delayed writes. |
| [Manual FSDP in LayerNormLinear](NormLinear/CORRECTNESS.md#manual-fsdp-and-the-returned-norm) and [LayerNormMLP](NormMLP/CORRECTNESS.md#manual-fsdp-and-activation-shapes) | On one rank, a returned 16×16 norm became a vector of length 256. With all parameters frozen in LayerNormLinear, backward instead reported a buffer and shape presence mismatch. |
| [LayerNormLinear returned norm](NormLinear/CORRECTNESS.md#known-missing-gradient) | Returning and gathering the norm suppressed its gradient on one rank. The norm bias received zeros instead of 16s in eager and compiled runs. |
| [LayerNormLinear and LayerNormMLP weight cache](NormLinear/CORRECTNESS.md#mixed-precision-workspace-counterexample) | With FP32 parameters, BF16 autocast and current scaling, a new quantized wrapper had logical dtype FP32 in eager mode and BF16 under compilation. The data buffers remained uint8. |
| [FSDP2 and LayerNormLinear](NormLinear/CORRECTNESS.md#fsdp2-and-mixed-dtype-backward) or [LayerNormMLP](NormMLP/CORRECTNESS.md#fsdp2-and-autocast) | With FP32 weights and BF16 autocast, a one-rank sharded call returned a result but backward raised an exception for a missing columnwise operand. BF16 weights passed. |
| [LayerNormMLP delayed weights](NormMLP/CORRECTNESS.md#delayed-gradient-counterexample) | With fewer than two trainable weights, the drain can pop an empty queue. A fused update can already have changed one buffer. |
| [LayerNormMLP with two pending jobs](NormMLP/CORRECTNESS.md#two-submissions-with-one-frozen-weight) | With FC1 frozen, the first drain wrote 32 to an entry of FC1 and 16 to FC2. Immediate backward left FC1 untouched and accumulated 48 on FC2. The second drain raised an empty-queue error. |
| [LayerNormMLP checkpoint](NormMLP/CORRECTNESS.md#checkpoint-replay-and-delayed-scaling) | Changing the ambient recipe at backward restored old forward scales. A later call differed from controls without the stale state. |
| [GroupedLinear](Grouped/CORRECTNESS.md#public-cuda-reproducer) | Freezing the first expert suppressed the second expert's requested update. Freezing only the second could still write that weight during delayed or fused training. The experiment used the split path. |
| [ops.GroupedLinear](GroupedOps/CORRECTNESS.md#two-independently-configured-weights) | Independent overwrite flags on split experts gave 2 instead of 1 in the second main buffer. Changing trainability after warming a Sequential could also suppress an update or write to a frozen weight. |
| [GroupedLinear calibration](Grouped/CORRECTNESS.md#calibration-without-fp8-execution) | With calibration enabled and FP8 execution disabled, the split path called `calibrate` on a missing quantizer. The same one-expert input without calibration returned 1. |
| [GroupedLinear delayed fallback](Grouped/CORRECTNESS.md#admission-and-independently-frozen-experts) | A native request fell back to split weights. A delayed call with applied bias raised after writing the weight gradient. |
| [BasicLinear and ops.Linear](LinearOps/README.md#conditional-overwrite-counterexample) | Two BF16 overwrites gave 1 then 2. Clearing the ordinary gradient between calls restored 1 then 1. The proof assumes that autograd retains an alias. |
| [L2Normalization and Inductor](Conversions/CORRECTNESS.md#l2-input-rank) | With both gradient switches active, compiling the scalar case raised a rank assertion. Eager and AOT eager worked. The length-one control passed backward with Inductor. |
| [Quantize and recipe changes](Conversions/CORRECTNESS.md#same-class-recipe-changes) | Reusing an op after changing current-scaling options gave a decoded 1.296875 instead of the fresh op's 1.25. |
| [Quantize and delayed scaling](Conversions/CORRECTNESS.md#delayed-scaling-state) | Raising the margin from zero to one kept the old scales, 448 and 57344. A fresh op produced 224 and 28672. The installed recipe representation differed in fields held constant. |
| [Quantize with a pending backward](Conversions/CORRECTNESS.md#outstanding-backward-calls) | An intervening call with FP8 disabled removed the quantizer needed by the first backward. Another call could substitute a different quantizer. |

## Public calls on CPU

| Layer and witness | Observation |
| --- | --- |
| [Sequential](Sequential/CORRECTNESS.md#public-call-and-cache) | After a first forward, replacing an Identity child using `set_submodule` left the old plan active. On −1 the output and gradient were −1 and 1 instead of zero and zero. Index assignment invalidated the plan. A [two-graph example](Sequential/CORRECTNESS.md#multiple-active-graphs) gave an extra-input gradient of 3 instead of 1. |
| [Reshape](ShapeOps/CORRECTNESS.md#public-call-and-shape-inference) | A scalar target in forward or a saved scalar shape in backward led to a call with no shape arguments and a TypeError. |
| [Reshape and AddExtraInput](ShapeOps/CORRECTNESS.md#broadcasting-across-operations) | With the two ops in one Sequential, broadcasting from width one to two gave the expected output but backward failed at reshape. Calling them separately reduced the main gradient to width one. |
| [Dropout](Elementwise/CORRECTNESS.md#public-admission-and-gradients) | One FP32 training element at probability one reached division by zero. Evaluation and training at probability zero returned the input. This concerns the unfused branch. |
| [LayerNorm and RMSNorm export mode](Norms/CORRECTNESS.md#combined-training-result) | In Python export mode the two-axis normalized shape led to a weight-shape error for LayerNorm and a last-axis result for RMSNorm. This separate runtime check lies outside the training proof. |

## Individual helpers

| Boundary | Observation and limit |
| --- | --- |
| [Masked softmax on GPU](DPA/SOFTMAX.md#reproducer-for-the-masked-operator) | For transposed BF16 input the real output was contiguous while the fake output preserved input strides. A public unfused DPA control supplied contiguous scores. |
| [L2Normalization on CPU](Conversions/CORRECTNESS.md#l2-input-rank) | A scalar passed public eager forward and backward. The real helper saved a scalar reciprocal norm while the fake predicted a length-one vector. |
| [Packed KV split on CPU](DPA/CORRECTNESS.md#packed-input-and-gradient-aliasing) | Two non-dense gradient views returned values 0 and 2 instead of 0 and 1 through the internal split helper. Reachability of these incoming strides from a public backend is unknown. |
| [LayerNormLinear workspace validation on CPU](NormLinear/CORRECTNESS.md#2d-block-weight-cache-counterexample) | When training needs columns after a row-only 2D block-weight call, real storage validation rejects the old workspace and fake validation accepts it. The check used actual storage and TensorSpec objects without running a kernel. |

## Conditional proofs

These witnesses depend on the linked contracts or deliberately test
inputs beyond a supported profile. No multi-GPU reproduction is implied.

| Boundary | Condition and conclusion |
| --- | --- |
| [Linear and LayerNormLinear](NormLinear/CORRECTNESS.md#frozen-weight-bulk-overlap-counterexample) | Under the local Userbuffers view contract, frozen weights can remove the GEMM that would have launched reduce-scatter. The two-rank witness returns 1 instead of 2. This case is outside the earlier Linear bulk-wgrad domain. |
| [LayerNormMLP](NormMLP/CORRECTNESS.md#overlap-and-gathered-residual-counterexample) | A gathered norm cotangent can be lost when a GEMM owns the reduction. A two-rank symbolic example loses a nonzero input gradient. |
| [MHA input projection](NormLinear/ATTENTION.md) | The sharded gradient failure and unsharded weight-cache mismatch propagate under the remaining child contracts. This composition does not exercise a compiled MHA graph. |
| [BasicLinear recipe refresh](LinearOps/CORRECTNESS.md#current-scaling-recipe-changes) | A second call switching from HYBRID to E4M3 still passed an E5M2 gradient quantizer. A reused fuser can also keep the prior power-of-two flag. |
| [BasicLinear communicator](LinearOps/CORRECTNESS.md#userbuffers) | An FP8 backward override can disable forward overlap but still request a nonquantized communicator in backward. A registry containing only FP8 communicators cannot satisfy the lookup. |
| [BasicLinear retained input](LinearOps/CORRECTNESS.md#fp8-storage-and-fsdp-gradients) | On a TN-only path, the caller's quantized input can lose its row representation even though the object is retained. |
| [Interleaved gates](Activations/CORRECTNESS.md#glu-interleaving) | With an incompatible width the fake shape can exist when reshape fails. Another incompatible shape mixes rows. |
| [Bias](Elementwise/CORRECTNESS.md#bias-partitioning) | Outside the specified local width, real broadcasting can increase the output width while the fake path keeps the input width. |
| [Normalization ops](Norms/CORRECTNESS.md#multi-axis-block-output-discrepancy) | For normalization over two axes, the real MXFP8 view can reject the restored shape while the fake returns a packed result. The kernel's matrix storage is assumed. |
| [MLA rotary backward](MLA/CORRECTNESS.md#rotary-gradient-and-incoming-storage) | When the contiguous reshape aliases the incoming query gradient, the in-place write can change the caller's tensor. A separate buffer preserves it. |
| [MLA](MLA/CORRECTNESS.md#delivered-weight-gradients) | The delegated backward helpers disagree on the weight-gradient slot with delay and no fusion. This is outside the compiled Linear domain. |
| [Sparse compression](Sparse/CORRECTNESS.md#python-checks-at-the-cudnn-boundary) | Lengths 1 and 2 with ratio 2 pass a packed helper despite the requirement for one complete block per sequence. The check stops before cuDNN. |
| [MoeDispatch](MoE/CORRECTNESS.md#graph-mode-validation-at-the-public-interface) | Graph fake dispatch can accept non-contiguous top-k indices that the C++ layout guard rejects. This is a validation difference outside the contiguous profile. |
| [MoE](MoE/CORRECTNESS.md#routing-and-admission) | The Python alignment guard can admit a negative value. The witness stops before native buffer allocation. |
| [Padding](Padding/CORRECTNESS.md#recipe-selection) | The first alignment persists across recipe changes. A default 32-row MXFP8 multiple need not satisfy a grouped consumer requiring multiples of 128. |
| [Rotary](Rotary/CORRECTNESS.md#public-constructor-and-forward) | An odd effective width rounds up by one in the output table. The interleaved empty sequence cannot infer the requested view. |
