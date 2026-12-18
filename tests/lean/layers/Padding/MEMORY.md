<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Fp8Padding and Fp8Unpadding storage

`PaddingStorage.memory` proves both peaks and final live bytes. The
extractor translates each Python rounding expression, runs the public
and autograd methods, and records allocations, contiguous copies and
kernel calls. It checks aligned and unaligned splits, empty groups,
gradient flags and strided incoming gradients.

Each group of m rows is rounded up to a multiple of positive alignment a.
`row_bound` bounds the total extra rows by the group count times a − 1.
Multiply rows by `rowBytes` (feature width times scalar size). Padding
goes from original to rounded bytes. Unpadding reverses these sizes.

The input and unrelated storage are live at entry. Aligned groups
return the same input and pass through any gradient. Otherwise forward
adds the destination plus kernel scratch and retains only the destination.
The context keeps Python sizes and flags. Active backward starts with
the previous live set and a fresh destination-sized gradient. The peak
adds a source-sized gradient, reverse-kernel scratch and one temporary
destination-sized copy if the incoming gradient is noncontiguous. The
copy and scratch disappear before return. Inactive backward adds nothing.

Assume viewable inputs, equal element sizes across both passes, caller
retention of inputs, outputs and incoming gradients, and no other device
saves. Incoming gradients occupy their logical bytes, with excess backing
storage charged to the unrelated baseline. Scratch coexists with the
result. CPU metadata and allocator reservation are excluded.
