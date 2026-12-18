-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMLARotary
import Mathlib.Tactic.Ring

namespace MLA.Rotary

def pair {T : Type} [CommRing T] (x y : T × T) := x.1*y.1+x.2*y.2

theorem adjoint {T : Type} [CommRing T] (v g c s : T × T) :
    pair g (forward v c s) = pair (pull g c s) v := by
  simp only [pair, forward, pull]
  ring

def after {T : Type} [CommRing T] (shared : Bool) (half : Nat) (c s : T × T)
    (g : Nat → T) (j : Nat) :=
  if shared then
    let b := pull (g (j/2), g (j/2 + half)) c s
    if j%2 = 0 then b.1 else b.2
  else g j

theorem preserved_iff {T : Type} [CommRing T] [Nontrivial T] (shared : Bool)
    (half : Nat) (h : 1 < half) (c s : T × T) :
    (∀ g j, j < 2*half → after shared half c s g j = g j) ↔ shared = false := by
  constructor
  · intro keeps
    cases shared
    · rfl
    have bad := keeps (fun i => if i = 1 then 1 else 0) 1 (by omega)
    simp [after, pull, show half ≠ 1 by omega] at bad
  · rintro rfl g j _
    rfl

#print axioms adjoint
#print axioms preserved_iff
end MLA.Rotary
