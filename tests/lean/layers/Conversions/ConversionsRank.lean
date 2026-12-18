-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedConversionsRank
import ConversionsAdmission

namespace L2Rank

theorem saved_shape_iff (xs : List Nat) : real xs = fake xs ↔ xs ≠ [] := by
  cases xs <;> simp [real, fake, reduced]

theorem rows (leading : List Nat) (width : Nat) :
    real (leading ++ [width]) = leading ++ [1] ∧
    fake (leading ++ [width]) = leading ++ [1] := by
  rw [(saved_shape_iff _).mpr (by simp)]
  simp [fake]

theorem scalar : real [] = [] ∧ fake [] = [1] := by decide

theorem invocation_iff (c : L2Public.Call) (ok : L2Public.ValidConfig c = true)
    (xs : List Nat) :
    let active := (L2Public.observed c).backward
    (if active then some (real xs) else none) = (if active then some (fake xs) else none) ↔
      c.enabled = false ∨ c.inp = false ∨ xs ≠ [] := by
  intro active
  cases a : c.enabled <;> cases b : c.inp <;>
    simp [active, L2Public.admission, ok, a, b, saved_shape_iff]

#print axioms saved_shape_iff
#print axioms rows
#print axioms scalar
#print axioms invocation_iff

end L2Rank
