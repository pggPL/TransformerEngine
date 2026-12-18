-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedRotary

namespace Rotary

noncomputable def position (length limit factor pos offset : ℝ) (pretrained scale : Bool) :=
  if pretrained && scale then
    if length > limit * factor then (pos + offset) * limit / length
    else (pos + offset) / factor
  else pos + offset

theorem frequency (length limit factor pos offset width base j : ℝ) (pretrained scale : Bool) :
    angle length limit factor pos offset width base j pretrained scale =
    position length limit factor pos offset pretrained scale / base ^ (2 * j / width) := by
  cases pretrained <;> cases scale <;> simp [angle, position, div_eq_mul_inv, mul_assoc]

theorem pairing (i k : Nat) (h : i < k) :
    channel k i false = i ∧ channel k (i+k) false = i ∧
    channel k (2*i) true = i ∧ channel k (2*i+1) true = i := by
  simp [channel, Nat.mod_eq_of_lt h]
  omega

#print axioms frequency
#print axioms pairing
end Rotary
