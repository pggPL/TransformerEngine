<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fusible operations and the custom-op boundary

`fuser_proof.py` executes the checkout's methods under [the symbolic
environment](fuser.py). The shared Lean namespace is `TEFuser`.

- `gate_correct` characterizes the decision for an active operation.
  The extractor varies the two passes independently, with LayerNorm as the
  concrete child. It tests a scalar keyword, extra inputs or outputs,
  registration, opaque quantizer eligibility, compilation, and CPU offload
  as a child-specific rejection. `pass_correct` transfers an operation's
  real/fake equality through this decision. `unregistered` proves fallback.
- `permits_iff` characterizes any list folded with the extracted group
  decision. The two-group probe runs `_custom_ops_unsupported_reason`
  with tensor or scalar keywords, extra channels and an independently
  supported or unsupported tail. It distinguishes a wholly frozen group
  from one crossing the backward cutoff. Backward ignores the former
  child's rejection. The keyword and extra-channel checks still apply.
  Generalization assumes the given plan and cutoff, summaries of the basic
  ops in each group and independent, pure child decisions.
- `run` and `dx` come from `FusibleOperation.fuser_forward` and
  `fuser_backward`. Extraction checks that setup runs only with gradients,
  and that the same branch supplies parameter gradients. `dx_correct`
  proves passthrough of the upstream gradient when `grad_input` is missing.
  Subclasses overriding these methods need their own checks.
- `payload_roundtrip` and `saved_ranges` prove by induction that every
  variable-width chunk survives flattening and slicing, including empty
  chunks and a nonzero starting cursor. The extractor runs one symbolic
  loop iteration from `_OutputPlan.parse` and from the autograd function's
  save and restore loops, checks `_assemble` slicing and checks release of
  the temporary context fields. The proof assumes correct chunk widths.

## Registration traces

[fuser_proof_ops.py](fuser_proof_ops.py) executes
`FusibleOperation._register_compile_ops`, `dynamo.register_custom_op`,
argument planning, base and wrapper operators, quantized dispatch,
`TensorSpec`, output planning, reconstruction and the layer handlers
for [norms](CORRECTNESS.md) and [L2Normalization](../Conversions/CORRECTNESS.md).
The recording replacement for `torch.library` invokes the registered
callables. It checks the fake planning call precedes the requested real
or fake implementation. It also checks field values, tensor metadata,
real buffer identity, the real nested result and the flat payload,
including the CUDA sentinel for a missing saved copy. Python checks
freshness and dense strides before emitting Lean observations.

The model assumes a single CUDA device, contiguous tensors, PyTorch
pytree and dispatcher semantics, and a quantized input fixture with a data
buffer and a scale buffer. The fixture supplies flatten and unflatten.
A separate norm output probe covers current-scaling FP8 with an optional
transpose. Other storage subclasses and recipes remain outside the
registration traces. `register_custom_op_with_autograd` has a
separate boundary. The checks exclude graph capture and lowering,
fusion-plan construction, dispatcher internals, numerical kernels and
arbitrary Python effects.
