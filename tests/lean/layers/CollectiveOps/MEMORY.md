<!-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- See LICENSE for license information. -->

# Collective storage

`CollectiveStorage.storage` gives the peak and final bytes per rank for both
passes. Entry includes the caller's other live allocations and the input.
Backward starts with the forward result still live and a fresh cotangent.
The operations save no extra tensors for backward.

For a shard of C bytes and a group of P ranks, the whole buffer is P × C.
The table shows extra bytes on multiple ranks before adding communication
workspace. A noncontiguous input needs a dense copy.

| Call | Extra peak | Fresh result |
| --- | --- | --- |
| AllGather forward or ReduceScatter backward | P × C plus any copy of C | P × C |
| ReduceScatter forward or AllGather backward | C plus any copy of P × C | C |
| AllReduce forward | Any copy of C | The same copy, otherwise an alias |
| AllReduce backward | 0 | Alias |

On one rank all outputs alias inputs and no communication workspace is
charged. The extractor executes both methods and the dense gather helper
with tagged allocations. It counts a detached alias once and checks which
copies survive the call. The Python profiles use one and three ranks and
8 × 16 shards. Lean generalizes these routes to arbitrary sizes.

Assumptions include valid dense unquantized inputs, equal shards and a
positive rank count. Temporary communication storage is a supplied peak
while all arguments and staging buffers are live. The model excludes any
later use by asynchronous work, allocator rounding and graph metadata.
