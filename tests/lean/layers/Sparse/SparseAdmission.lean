-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparseAdmission

namespace Sparse.Admission

def PythonAccepts (c : Request) : Prop :=
  (¬ ctorRejects c ∧ ¬ ropeRejects c) ∧ ¬ forwardRejects c ∧ (c.packed → ¬ packedRejects c)

theorem constructor_iff (c : Request) :
    Constructor c ↔ ¬ ctorRejects c ∧ ¬ ropeRejects c := by
  simp [Constructor, ctorRejects, ropeRejects, Request.packed, Request.csa, not_or]
  grind

private theorem complete (m r : Nat) (hr : 0 < r) : m / r ≠ 0 ↔ r ≤ m := by
  rw [← Nat.pos_iff_ne_zero]
  change 1 ≤ m / r ↔ _
  rw [Nat.le_div_iff_mul_le hr, Nat.one_mul]

theorem packed_iff (c : Request) (hr : 0 < c.ratio) : Packed c ↔ ¬ packedRejects c := by
  simp [Packed, packedRejects, not_or, complete _ _ hr]
  grind

theorem valid_iff_python (c : Request) : ValidConfig c ↔ PythonAccepts c := by
  unfold ValidConfig PythonAccepts
  rw [← constructor_iff]
  by_cases hc : Constructor c
  · have hr : 0 < c.ratio := by unfold Constructor at hc; grind
    by_cases hp : c.packed <;>
      simp [hc, hp, forwardRejects, not_or, packed_iff c hr, complete _ _ hr] <;> grind
  · simp [hc]

#print axioms constructor_iff
#print axioms packed_iff
#print axioms valid_iff_python

end Sparse.Admission
