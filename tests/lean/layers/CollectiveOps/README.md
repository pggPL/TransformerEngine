<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Basic collective operations

`extract.py` runs the checkout's AllGather, ReduceScatter and AllReduce
constructors, `op_forward` and `op_backward` on symbolic dense buffers. It
distinguishes singleton groups, checks group selection, the reduce-scatter
allocation and the scalar and indivisible-row errors on multiple ranks.
Both settings of `reduce_in_backward` yield the same AllReduce trace.

Lean proves all six elementwise formulas for arbitrary rank and shard counts
under exact communication contracts. A local buffer has one flattened shard
per rank. A full buffer has one shard per source on each destination rank.
The pairings prove that gathering and reduce-scattering are adjoints.
AllReduce counts a replicated output once, with the same incoming gradient
on every rank. Its identity backward requires that convention. Independent
losses on every rank would require a sum of the incoming gradients.

The extraction, representation of contiguous buffers and singleton views,
and native collective semantics are trusted. Arithmetic is exact over a
semiring. The proofs exclude quantized data, aliasing and mutation effects
outside the returned value, rank failures, synchronization and rounding.
