<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# TransformerLayer and DropPath storage

`memory.py` executes the constructor and forward through the value extractor.
`order` compares the observed calls and merge flags with the encoder, decoder
and parallel architectures. Cross-attention skips DropPath. Parallel branches
share the input and feed one merge. The 64 layouts include 28 constructor
rejections. Parallel execution excludes decoder, post-norm residual and final
norm. Rejected layouts are outside the claim. An empty generated plan denotes
a combination with no admitted layout.

## Byte contracts

The training profile uses contiguous FP32 sequence-first tensors. For S tokens
per sequence, batch B and width H, X = 4SBH. Entry includes parameters, hidden
input, encoder input, externally supplied masks and other live storage.
Backward adds a distinct X-byte incoming gradient. Outputs remain live.

Each child supplies a `Block` for the chosen flags and shape.

* `saved` survives until that child's backward. `localOut` covers storage held
  by Python tuples until forward returns. `returned` is the final result.
  Count each allocation once. The producing merge pays for the next hidden
  input. Saved aliases of it, returned bias parameters and normalized tensors
  already counted in the child require no second charge.
* `grad` includes final parameter gradients, dHidden and dEncoder at their
  producing children. `edge` covers intermediate gradients conservatively
  pinned to backward exit. Include residual accumulation and parallel fan-in
  in the responsible child's gradient and scratch costs. The merge charges
  one X-byte gradient shared by both parallel branches. A separate bias
  reduction belongs to the merge only when the child returns that bias.
* For a child forward peak increase F, set `fScratch` to at least
  max(0, F − saved − localOut − returned). For a backward increase G above
  all live saves and incoming gradients, set `bScratch` to at least
  max(0, G − grad − edge). Include any additional workspace or live aliases.

`transformer` gives exact peaks for this conservative block schedule. Forward
takes the maximum child peak plus preceding live storage. Backward executes
the reverse of `ys`, normally the forward plan. At each step it includes
unreleased saves and earlier gradient writes. For any permutation, `cap`
bounds this by all saves plus all writes plus the largest single scratch cost.
This covers either order of the parallel branches, assuming each block runs
once without interleaving. `training_bound` lifts the result to traces that
satisfy `LayerMemory.covers` at each block and phase cleanup. These contracts
do not establish a particular autograd order or allocator behavior.

## Residual and path

`merge_bound` checks the forward merge budget against an eager schedule
with an optional broadcast add, one byte of dropout mask per element,
optional DropPath and residual addition. `dropTemp` covers dropout workspace.
Backward assumes the mask, one gradient edge, an extra X-byte temporary and
`gradTemp` for other workspace, including bias reduction. The extractor
checks four residual expressions with fusion disabled.

`dropPath` covers four training/rate combinations. Bypass returns an alias
and passes its gradient through. Active DropPath uses a D = 4S byte mask.
The random draw and shifted mask overlap, floor is in-place and scaling
overlaps the new output. Forward adds max(2D, D + 2X) at peak and retains
D + X. The assumed multiplication and division pullbacks allocate fresh
gradients in that order, releasing the mask after multiplication. Their peak
increase above backward entry is X + max(0, X − D).
