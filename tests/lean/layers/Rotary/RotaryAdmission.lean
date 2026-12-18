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

theorem public_table {fake real : Children} (hf : Contract fake) (hr : Contract real)
    (dim seq dev : Nat) (pct base limit factor offset : ℝ)
    (interleaved pretrained scale : Bool) (hc : ValidConfig dim seq pct interleaved) :
    let w := width dim pct
    let h := frequencies (effective dim pct)
    let run := fun k => python k seq h dev interleaved (pretrained && scale)
    viewAccepts seq interleaved ∧ run fake = run real ∧
    run real = (tensor [h] dev, tensor [seq, 1, 1, w + w % 2] dev) ∧
    (run real).1.grad = false ∧ (run real).2.grad = false ∧
    ∀ row : Fin seq, ∀ lane : Fin (w + w % 2),
      let j := channel h lane.val interleaved
      let index := if interleaved then lane.val / 2 else lane.val % h
      j < h ∧ 2 * j < w ∧
      angle seq limit factor row.val offset (effective dim pct) base j pretrained scale =
        position seq limit factor row.val offset pretrained scale / base ^ (2 * (index : ℝ) / w) := by
  have layout := public_layout hr dim seq dev pct interleaved (pretrained && scale) hc
  have agree := fake_real hf hr seq (frequencies (effective dim pct)) dev interleaved
    (pretrained && scale)
  refine ⟨layout.1, agree.1, layout.2, agree.2.1, agree.2.2, ?_⟩
  intro row lane
  have bound : channel (frequencies (effective dim pct)) lane.val interleaved <
      frequencies (effective dim pct) := by
    rw [width_eq]
    have positive := hc.2.1
    have := lane.isLt
    unfold channel frequencies
    split
    · omega
    · exact Nat.mod_lt _ (by omega)
  refine ⟨bound, ?_, ?_⟩
  · rw [width_eq] at bound ⊢
    unfold frequencies at *
    omega
  · rw [frequency, width_eq]
    rfl

#print axioms public_table
#print axioms width_eq
#print axioms valid_iff_python
#print axioms exact_width
#print axioms width_rounding
#print axioms public_layout
#print axioms odd_example
end Rotary
