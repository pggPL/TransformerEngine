-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMLAAdmission

namespace MLA.Admission

def Available (c : System) : Prop :=
  c.enabled ∧ c.installed ∧ c.recent ∧ c.sm100 ∧ c.kernel

theorem support_iff (c : System) : c.observed ↔ Available c := by
  simp [System.observed, Available]

def ValidConfig (c : Call) : Prop :=
  (c.group → ¬ c.multi) ∧ c.rms ∧
  (c.fp8 → ¬ c.wrongWeight ∧ ¬ c.missing ∧ ¬ c.swizzled) ∧ c.triton

theorem admission_iff (c : Call) : c.observed ↔ ValidConfig c := by
  unfold Call.observed ValidConfig
  grind

theorem column_view_iff (s b : Nat) (batch : 0 < b) (aligned : 32 ∣ s * b) :
    scaleRows s b = s * b / 32 ↔ 32 ∣ s := by
  unfold scaleRows
  constructor
  · intro h
    have e : s / 32 * 32 * b = s * b := by
      rw [Nat.mul_right_comm, h, Nat.div_mul_cancel aligned]
    exact Nat.dvd_of_mod_eq_zero (by have := Nat.eq_of_mul_eq_mul_right batch e; omega)
  · intro h
    apply Nat.eq_of_mul_eq_mul_right (show 0 < 32 by decide)
    rw [Nat.mul_right_comm, Nat.div_mul_cancel h, Nat.div_mul_cancel aligned]

theorem smallest_misaligned_sequence : scaleRows 1 32 ≠ (1 * 32) / 32 := by decide

#print axioms support_iff
#print axioms admission_iff
#print axioms column_view_iff
#print axioms smallest_misaligned_sequence
end MLA.Admission
