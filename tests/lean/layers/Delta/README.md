<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Local delta attention

`extract.py` runs the checkout's GatedDeltaNetAttention, GatedDeltaNet2Attention,
GatedDeltaProductAttention and KimiDeltaAttention from public `forward` through
direct or checkpointed dispatch, the variant adapter, `_run`, `_to_thd` and
`_call_op`. It checks 5,136 symbolic calls against 48 generated expressions.
They vary THD/BSHD/SBHD, configured or overridden format, final state,
checkpointing, initial state and valid combinations of gate options, including
optional safe-gate parameters. Dense offsets are implicit. THD offsets are supplied.

`dispatch` proves the kernel arguments, layout conversions, checkpoint positional
arguments and returned values for arbitrary tensors, metadata, kernel and
checkpoint function. Metadata maps names to opaque values or absence. The
checkpoint list identifies the original inputs by name. `forward` transfers
the kernel's output and recurrent state through a value-preserving checkpoint.
`householder_order` proves that GDP packs update j of token t into row tN+j.
`output_coordinate` identifies each restored feature with its native head and channel.

The model assumes a prepared local module, successful validation, valid extents
and indices, correct offset resolution, the stated row-major view semantics and
the specialized kernel contract. Python extraction and symbolic bindings are
trusted. These checks omit constructor and rejection behavior, context parallelism,
Dynamo, backward, storage aliasing and the numerical recurrence inside cuDNN.
