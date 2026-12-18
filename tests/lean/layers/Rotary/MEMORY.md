<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# RotaryPositionEmbedding storage

`RotaryStorage.memory` proves the peak and retained FP32 bytes for
generating the rotary table. The extractor runs the constructor and
forward with symbolic buffers, observing live objects through weak
references. It checks both channel layouts, disabled interpolation,
fixed scaling and dynamic scaling at length 32 and width 128.

After construction, the baseline includes the inverse-frequency buffer
(4 bytes per frequency) and unrelated allocations. Let S be four times
the sequence length and F be S times half the effective even width.
The range and its shifted copy coexist at 2S. Scaling updates the shifted
vector in place. The outer product needs S + F, and concatenation or
stacking needs S + 3F. `extra` takes the largest of these costs after
adding each operation's private scratch. Repeated frequency operands
alias one storage. Views and the final reshape alias their inputs.
Only the 2F-byte table remains above the baseline.

There is no autograd backward call for this table generator. Its public
arguments are integers and the registered frequency buffer does not
require gradients. The empty backward schedule leaves storage unchanged.
Applying the table to differentiable attention inputs is a separate
operation. The proof assumes eager CPython lifetimes, contiguous outputs,
positive even width, FP32 buffers and scratch coexisting with results.
Constructor temporaries and allocator reservation are excluded.
