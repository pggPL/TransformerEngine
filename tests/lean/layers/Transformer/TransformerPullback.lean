-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedTransformerPullback

namespace TETransformer.Pullback
open Joint (Tex TexContracts Vec)
open TELinear NormMLP

variable {m k n h : ℕ} {t₁ : Tex n k} {t₂ : Tex k h}

def lost (c : Request) := c.parallel && c.bias && !c.dw2

theorem missing_iff (c : Request) :
    (c.bias ∧ ¬delivered c) ↔ lost c := by
  unfold delivered lost
  grind

def seeded (a : NormMLP.Inputs m k n h) :=
  {a with residual := a.g, gb := db a.g}

def skip (c : Request) (x att : Mat m k) : Mat m k :=
  if c.parallel then x + att else if c.post then 0 else x

def complete (c : Request) : NormMLP.Config := {config c with dw₂ := true}

private theorem broadcast (g : Mat m k) (v : Vec k) :
    pair g (lift v) = inner (db g) v := by
  simp only [pair, lift, inner, db, Finset.sum_mul]
  rw [Finset.sum_comm]

private theorem add (g x y : Mat m k) :
    pair g (x+y) = pair g x + pair g y := by
  simp [pair, mul_add, Finset.sum_add_distrib]

variable (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
  (p : Layers m k n h) (c : Request) (a : NormMLP.Inputs m k n h)

include h₁ h₂ in
theorem merged_loss (att : Mat m k) :
    pair a.g (merged c a.x att (python p t₁ t₂ (config c) (seeded a))) =
    loss (seeded a) (python p t₁ t₂ (complete c) (seeded a)) +
      pair a.g (skip c a.x att) := by
  cases b : c.bias <;> cases r : c.parallel <;> cases u : c.post <;> cases w : c.dw2 <;>
    simp [merged, loss, config, complete, seeded, skip, observed h₁ h₂, missing, b, r, u, w,
      NormMLP.reference, normalize, preAct, add, broadcast] <;> simp [pair, inner] <;> ring

def correction (c : Request) (a : NormMLP.Inputs m k n h) (d : Direction m k n h) :=
  if lost c then inner (db a.g) d.b₂ else 0

include h₁ h₂ in
theorem correction_eq (d : Direction m k n h) (hw : c.dw2 = false → d.w₂ = 0) :
    dot (python p t₁ t₂ (complete c) (seeded a)) d =
      dot (python p t₁ t₂ (config c) (seeded a)) d + correction c a d := by
  cases w : c.dw2
  · have z := hw w
    cases b : c.bias <;> cases r : c.parallel <;>
      simp [complete, observed h₁ h₂, config, w, missing, correction, lost, b, r,
        dot, NormMLP.reference, seeded, z, normalize, preAct, pair, inner]
  · simp [complete, config, w, correction, lost]

private theorem line (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t*b) b 0 := by
  simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const b).const_add a)

private theorem skip_derivative (att v : Mat m k) (d : Direction m k n h) :
    HasDerivAt (fun r => pair a.g (skip c (perturb a d r).x (shift att v r)))
      (pair a.g (skip c d.x v)) 0 := by
  apply HasDerivAt.fun_sum
  intro i _
  apply HasDerivAt.fun_sum
  intro j _
  apply HasDerivAt.const_mul
  unfold skip
  cases b : c.parallel <;> cases u : c.post <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · exact line _ _
  · exact hasDerivAt_const _ _
  all_goals exact (line _ _).fun_add (line _ _)

def objective (p : Layers m k n h) (t₁ : Tex n k) (t₂ : Tex k h)
    (c : Request) (a : NormMLP.Inputs m k n h) (att v : Mat m k) (d : Direction m k n h)
    (r : ℝ) : ℝ :=
  let u := perturb a d r
  pair a.g (merged c u.x (shift att v r) (python p t₁ t₂ (config c) (seeded u)))

include h₁ h₂ in
theorem pullback_iff (att v : Mat m k) (d : Direction m k n h)
    (hw₁ : c.dw1 = false → d.w₁ = 0) (hw₂ : c.dw2 = false → d.w₂ = 0)
    (hn : NormContract p (config c) (seeded a) d)
    (ha : ActContract p .relu (preAct p (config c) (seeded a))) :
    HasDerivAt (objective p t₁ t₂ c a att v d)
      (dot (python p t₁ t₂ (config c) (seeded a)) d + pair a.g (skip c d.x v)) 0 ↔
      lost c = false ∨ inner (db a.g) d.b₂ = 0 := by
  have der := NormMLP.derivative h₁ h₂ p (complete c) (seeded a) d
    (by simp [complete, missing]) hw₁ (by simp [complete]) hn ha
  have f : objective p t₁ t₂ c a att v d =
      fun r => loss (seeded a) (python p t₁ t₂ (complete c) (perturb (seeded a) d r)) +
        pair a.g (skip c (perturb a d r).x (shift att v r)) := by
    funext r
    exact merged_loss h₁ h₂ p c (perturb a d r) (shift att v r)
  rw [correction_eq h₁ h₂ p c a d hw₂] at der
  have full := der.fun_add (skip_derivative c a att v d)
  rw [f]
  constructor
  · intro observed
    have e := full.unique observed
    simpa [correction, or_iff_not_imp_left] using e
  · intro ok
    have zero : correction c a d = 0 := by unfold correction; grind
    simpa [zero] using full

#print axioms missing_iff
#print axioms merged_loss
#print axioms correction_eq
#print axioms pullback_iff
end TETransformer.Pullback
