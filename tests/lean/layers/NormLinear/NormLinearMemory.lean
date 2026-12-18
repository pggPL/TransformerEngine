-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearMemory

namespace NormLinearMemory
open ProjectionMemory LayerMemory

theorem routes (c : Flags) : python c = expected true c := by
  simp only [python, expected, Events.mk.injEq]
  repeat' apply And.intro
  all_goals grind

theorem memory (s : Size) (t : Scratch) (c : Flags) :
    Budget s t c (python c) (expected true c) := by
  rw [routes]
  exact budget s t c _

theorem frozen_return (s : Size) (t : Scratch) (c : Flags) (base : Nat) :
    let hidden := python {c with train := true, dw := false, fp8 := true, returnNorm := false}
    let exposed := python {c with train := true, dw := false, fp8 := true, returnNorm := true}
    endLive base (forward s t exposed) = endLive base (forward s t hidden) + s.x + s.qx := by
  simp only [routes, (forward_correct base s t _).2.2]
  simp [publicBytes, retained, cost, activation, statistics, expected]
  omega

theorem clear_bytes (s : Size) (c : Flags) (h : (python c).clearAct = true) :
    let e := python c
    e.savedAct = true ∧ cleared s e + cost e.quantAct 4 = activation s e := by
  have ho : c.train = true ∧ c.dw = true ∧ c.returnNorm = false ∧ c.delay = false := by
    simp [routes, expected] at h
    grind
  obtain ⟨tr, dw, ret, dl⟩ := ho
  cases q : c.fp8 <;>
    simp [routes, expected, cleared, activation, cost, tr, dw, ret, dl, q, Size.qx]

#print axioms routes
#print axioms memory
#print axioms frozen_return
#print axioms clear_bytes
end NormLinearMemory
