-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearMemory

namespace LinearMemory
open ProjectionMemory LayerMemory

theorem routes (c : Flags) : python c = expected false c := by
  simp only [python, expected, Events.mk.injEq]
  repeat' apply And.intro
  all_goals grind

theorem memory (s : Size) (t : Scratch) (c : Flags) :
    Budget s t c (python c) (expected false c) := by
  rw [routes]
  exact budget s t c _

theorem save_original (s : Size) (c : Flags) :
    let keep := python {c with train := true, dw := true, fp8 := true, delay := true, save := false}
    let redo := python {c with train := true, dw := true, fp8 := true, delay := true, save := true}
    retained s keep = s.qx + s.qw ∧ retained s redo = s.qw ∧
    replay s keep = 0 ∧ replay s redo = s.qx ∧
    pending s keep = s.qx + s.qy ∧ pending s redo = s.qx + s.qy := by
  simp [routes, expected, retained, replay, pending, cost, activation]

#print axioms routes
#print axioms memory
#print axioms save_original
end LinearMemory
