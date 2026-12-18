<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# TransformerLayer and DropPath

`transformer_correct` compares the extracted forward result with a composition
of normalized projections, dropout and residual additions. It checks where
each residual originates, which input feeds cross-attention and the MLP,
whether a projection adds its bias internally, and where output normalization
runs. Parallel attention and MLP share the input and have separate norms.
Decoder cross-attention skips DropPath.

`extract.py` executes the checkout's constructor and forward on symbolic
values. It covers the Cartesian product of encoder/decoder, post-norm
residual, output norm, parallel branches, bias, DropPath, training, fusion
and the export flag. Seven of the sixteen architecture combinations reject
parallel execution. Across all flags this gives 224 rejections and 288
forward traces. It separately executes `_bias_dropout_add` and its Python
JIT helpers on 48 configurations including absent, empty and present bias.
`dropPath_correct` checks the scaling and mask expression for training
and evaluation with zero and positive rates.

`Contracts` assumes the attention, MLP and final normalization results,
including the tuple conventions used by the extractor. Native arithmetic,
dropout and per-call random draws are parameters. Python extraction checks
a dense FP32 profile of shape (8, 2, 64), four heads, hidden dropout 0.125
and path rates 0 or 0.25, including the draw shape (8, 1, 1). The check
uses default masks without AMP. It does not model other attention kwargs,
parallel communication, numerical error, RNG state, JIT compilation,
actual export or backward.
