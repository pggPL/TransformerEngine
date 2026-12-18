-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPCheckpoint

namespace NormMLP.Checkpoint
open Quantized Joint TELinear

def lost (t : Training) (a : Ambient) (replay : Bool) : Prop :=
  t = .delayed ∧ replay ∧ a ≠ .defaultDelayed

instance (t a r) : Decidable (lost t a r) := by unfold lost; infer_instance

def expected (t : Training) : Version × Version :=
  if t = .delayed then (.next, .next) else (.start, .start)

theorem state (t a r) :
    observed t a r = if lost t a r then (.start, .written) else expected t := by
  cases t <;> cases a <;> cases r <;> decide

theorem restored_iff (t a r) : observed t a r = expected t ↔ ¬ lost t a r := by
  rw [state]
  by_cases h : lost t a r
  · simp [expected, h.1]
  · simp [h]

theorem next_scale_iff {S : Type} (old updated : S) (t a r) (ht : t = .delayed) :
    (if (observed t a r).1 = .next then updated else old) = updated ↔
      r = false ∨ a = .defaultDelayed ∨ old = updated := by
  subst t
  cases r <;> cases a <;> simp [observed]

theorem products {m k n h : ℕ} {t₁ : Tex n k} {t₂ : Tex k h}
    (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (p : Layers m k n h) (q : Quantizers m k n h) (c : Profile) (a : Inputs m k n h) :
    traced p t₁ t₂ q c a = Quantized.reference p q c a := by
  exact Quantized.products h₁ h₂ p q c a

#print axioms state
#print axioms restored_iff
#print axioms next_scale_iff
#print axioms products
end NormMLP.Checkpoint
