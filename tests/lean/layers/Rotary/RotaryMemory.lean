-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
import ExtractedRotaryMemory

open LayerMemory
namespace RotaryStorage

structure Scratch where
  range : Nat
  shift : Nat
  scale : Nat
  outer : Nat
  cat : Nat
  stack : Nat

def extra (t : Scratch) (interleaved scaled : Bool) (seq freq : Nat) :=
  let build := max (seq + t.range) (2 * seq + t.shift)
  let positions := if scaled then max build (seq + t.scale) else build
  let layout := if interleaved then t.stack else t.cat
  max positions (seq + freq + max t.outer (2 * freq + layout))

theorem memory (t : Scratch) (interleaved scaled : Bool) (unrelated length half : Nat) :
    let start := unrelated + 4 * half
    let seq := 4 * length
    let freq := seq * half
    let f := forward seq freq t.range t.shift t.scale t.outer t.cat t.stack interleaved scaled
    let b : List Step := []
    valid start f ∧ peak start f = start + extra t interleaved scaled seq freq ∧
    endLive start f = start + 2 * freq ∧
    valid (endLive start f) b ∧ peak (endLive start f) b = start + 2 * freq ∧
    endLive (endLive start f) b = start + 2 * freq := by
  cases interleaved <;> cases scaled <;>
    simp [forward, valid, peak, endLive, extra, ← Nat.add_max_add_left, Nat.max_assoc,
      Nat.two_mul, Nat.add_assoc] <;> omega

#print axioms memory
end RotaryStorage
