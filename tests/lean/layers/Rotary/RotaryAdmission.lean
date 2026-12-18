-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedRotaryAdmission

namespace Rotary
open RotaryMetadata

noncomputable def width (dim : Nat) (pct : ℝ) : Nat :=
  ⌊(dim : ℝ) * min pct 1⌋₊

theorem width_eq (dim : Nat) (pct : ℝ) : effective dim pct = width dim pct := by
  by_cases h : pct < 1
  · simp [effective, width, h, min_eq_left h.le]
  · simp [effective, width, h, min_eq_right (not_lt.mp h)]

def ValidConfig (dim seq : Nat) (pct : ℝ) (interleaved : Bool) :=
  0 < pct ∧ 0 < width dim pct ∧ (interleaved → 0 < seq)

theorem valid_iff_python (dim seq : Nat) (pct : ℝ) (interleaved : Bool) :
    ValidConfig dim seq pct interleaved ↔
      0 < pct ∧ 0 < effective dim pct ∧ viewAccepts seq interleaved := by
  cases interleaved <;> simp [ValidConfig, viewAccepts, width_eq]

theorem exact_width (n : Nat) : frequencies n + frequencies n = n ↔ n % 2 = 0 := by
  unfold frequencies
  omega

theorem width_rounding (n : Nat) : frequencies n + frequencies n = n + n % 2 := by
  unfold frequencies
  omega

theorem public_layout {k : Children} (hk : Contract k) (dim seq dev : Nat) (pct : ℝ)
    (interleaved scaled : Bool) (hc : ValidConfig dim seq pct interleaved) :
    let h := frequencies (effective dim pct)
    let w := width dim pct
    viewAccepts seq interleaved ∧
    python k seq h dev interleaved scaled =
      (tensor [h] dev, tensor [seq, 1, 1, w + w % 2] dev) := by
  refine ⟨((valid_iff_python _ _ _ _).mp hc).2.2, ?_⟩
  rw [metadata hk, width_rounding, width_eq]

theorem odd_example :
    effective 6 (1/2) = 3 ∧ frequencies 3 + frequencies 3 = 4 := by
  constructor
  · norm_num [effective]
  · decide

#print axioms width_eq
#print axioms valid_iff_python
#print axioms exact_width
#print axioms width_rounding
#print axioms public_layout
#print axioms odd_example
end Rotary
