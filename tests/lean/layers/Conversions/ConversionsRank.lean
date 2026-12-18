-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedConversionsRank

namespace L2Rank

theorem saved_shape_iff (xs : List Nat) : real xs = fake xs ↔ xs ≠ [] := by
  cases xs <;> simp [real, fake, reduced]

theorem rows (leading : List Nat) (width : Nat) :
    real (leading ++ [width]) = leading ++ [1] ∧
    fake (leading ++ [width]) = leading ++ [1] := by
  rw [(saved_shape_iff _).mpr (by simp)]
  simp [fake]

theorem scalar : real [] = [] ∧ fake [] = [1] := by decide

#print axioms saved_shape_iff
#print axioms rows
#print axioms scalar

end L2Rank
