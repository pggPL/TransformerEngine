-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormsReshape

namespace NormReshape
open NormBlocks

deriving instance DecidableEq for Recipe

theorem storage_iff (m p n : Nat) (hn : 0 < n) (r : Recipe) :
    allowed m p n r = true ↔ r = .mx4 ∨ (p = 1 ∧ (r ≠ .block2Input ∨ m = 1)) := by
  have h : n = p * n ↔ p = 1 := by
    constructor
    · intro e
      exact Nat.eq_of_mul_eq_mul_right hn (by rw [Nat.one_mul, e.symm])
    · rintro rfl
      simp
  cases r <;> simp [allowed,h]
  omega

theorem dispatch (r : Recipe) (one : Bool) :
    let guard := allowed 128 (if one then 1 else 2) 128 r
    let out : Result := if r = .mx4 then .dense else .packed
    fake r one = out ∧ eager r one = real r one ∧
      real r one = (if guard then out else .invalidView) := by
  cases r <;> cases one <;> decide

theorem agreement_iff (r : Recipe) (one : Bool) :
    real r one = fake r one ↔ r = .mx4 ∨ (one = true ∧ r ≠ .block2Input) := by
  cases r <;> cases one <;> decide

theorem mx8_witness :
    real .mx8 false = .invalidView ∧ fake .mx8 false = .packed := by decide

#print axioms storage_iff
#print axioms dispatch
#print axioms agreement_iff
#print axioms mx8_witness
end NormReshape
