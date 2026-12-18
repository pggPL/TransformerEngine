-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LinearConfig
open ParallelLinear

private def tag [Repr α] (v : α) := ((reprStr v).splitOn ".").getLast!

private def axis [Repr α] (xs : List α) := String.intercalate "," (xs.map tag)

def main : IO Unit := do
  for ⟨r, p, s, a⟩ in blocks do
    let axes := [axis a.requests, axis a.batches, axis a.writes, axis a.biases,
      axis a.replays, axis a.save, axis a.compiling, axis a.extra]
    let size := a.requests.length * a.batches.length * a.writes.length *
      a.biases.length * a.replays.length * a.save.length * a.compiling.length * a.extra.length
    IO.println (String.intercalate " " ([toString size, tag r.recipe, tag r.mode,
      tag r.overlap, tag r.backend, tag p, tag s] ++ axes))
