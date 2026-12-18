<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fp8Padding and Fp8Unpadding

The extractor translates both size expressions from Python and runs the public
and autograd functions with abstract row buffers. It exercises explicit and
recipe-provided alignment, zero-length groups, aligned and unaligned inputs,
gradient mode and the input gradient flag. It checks row counts, argument order,
dtype, device and output identity on those paths.

`aligned` proves that every group is rounded to the first multiple of a
positive alignment at or above its original length. `row_counts` connects this
formula to lists of rows. `forward_backward` proves that composing the two
layers restores arbitrary groups and that traversing the gradients in reverse
order restores any upstream gradient. It assumes the row kernels copy the
right prefixes and append zero rows, that both layers use the same alignment
and splits, and that reshaping is valid. The selection of those routes by
Python is tested on representative inputs, without proving the CUDA kernels.
