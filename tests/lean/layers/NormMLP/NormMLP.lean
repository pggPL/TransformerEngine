-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLP

namespace NormMLP
open Joint TELinear

variable {m k n h : ℕ} {t₁ : Tex n k} {t₂ : Tex k h}

private theorem bias_after (x : Mat m k) (w : Mat n k) (b : Vec n) :
    plusBias (forward x w 0) b = forward x w b := by
  funext i j
  simp [plusBias, forward]

def missing (c : Config) : Prop := c.bias = .applied ∧ c.dw₂ = false

instance (c : Config) : Decidable (missing c) := by unfold missing; infer_instance

set_option maxHeartbeats 1500000 in
theorem observed (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (p : Layers m k n h) (c : Config) (a : Inputs m k n h) :
    python p t₁ t₂ c a = if missing c then { reference p c a with db₂ := none }
      else reference p c a := by
  simp [python, h₁.tn, h₁.nn, h₁.nt, h₁.reduce, h₂.tn, h₂.nn, h₂.nt, h₂.reduce, bias_after]
  cases hr : c.rms <;> cases hb : c.bias <;> cases hw : c.dw₂ <;>
    simp [missing, reference, normalize, preAct, hr, hb, hw] <;>
    cases c.aux <;> simp

theorem correct_iff (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (p : Layers m k n h) (c : Config) (a : Inputs m k n h) :
    python p t₁ t₂ c a = reference p c a ↔ ¬ missing c := by
  rw [observed h₁ h₂]
  by_cases hm : missing c
  · simp [hm, reference, hm.1]
  · simp [hm]

theorem frozen_fc2 (t₁ : Tex n k) (t₂ : Tex k h)
    (p : Layers m k n h) (c : Config) (a : Inputs m k n h)
    (hb : c.bias = .applied) (hw : c.dw₂ = false) :
    (python p t₁ t₂ c a).db₂ = none ∧ (reference p c a).db₂ = some (db a.g) := by
  simp [python, reference, hb, hw]

#print axioms observed
#print axioms correct_iff
#print axioms frozen_fc2

def Tangent (f : ℝ → Mat m n) (u : Mat m n) : Prop :=
  ∀ i j, HasDerivAt (fun r => f r i j) (u i j) 0

def inner (x y : Vec n) := ∑ j, x j * y j

def shift (x u : Mat m n) (r : ℝ) : Mat m n := fun i j => x i j + r * u i j
def slide (b z : Vec n) (r : ℝ) : Vec n := fun j => b j + r * z j

@[simp] private theorem shift_zero (x u : Mat m n) : shift x u 0 = x := by
  funext i j
  simp [shift]

@[simp] private theorem slide_zero (b z : Vec n) : slide b z 0 = b := by
  funext j
  simp [slide]

private theorem line (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const b).const_add a)

private theorem paired {f : ℝ → Mat m n} {u : Mat m n} (hf : Tangent f u) (g : Mat m n) :
    HasDerivAt (fun r => pair g (f r)) (pair g u) 0 := by
  unfold pair
  exact HasDerivAt.fun_sum fun i _ =>
    HasDerivAt.fun_sum fun j _ => (hf i j).const_mul _

private def linearDelta (x u : Mat m k) (w v : Mat n k) (z : Vec n) : Mat m n :=
  fun i j => (∑ l, (u i l * w j l + x i l * v j l)) + z j

private theorem linearCurve {f : ℝ → Mat m k} {u : Mat m k} (hf : Tangent f u)
    (w v : Mat n k) (b z : Vec n) :
    Tangent (fun r => forward (f r) (shift w v r) (slide b z r))
      (linearDelta (f 0) u w v z) := by
  intro i j
  refine HasDerivAt.fun_add (HasDerivAt.fun_sum fun l _ => ?_) (line _ _)
  simpa [tr, shift] using (hf i l).fun_mul (line (w j l) (v j l))

private theorem affine {f : ℝ → Mat m k} {u : Mat m k} (hf : Tangent f u)
    (w v : Mat n k) (b z : Vec n) :
    ∃ dy, Tangent (fun r => forward (f r) (shift w v r) (slide b z r)) dy ∧
      ∀ g, pair g dy = pair (dX g w) u + pair (dW g (f 0)) v + inner (db g) z := by
  refine ⟨_, linearCurve hf w v b z, fun g => ?_⟩
  have hu : Tangent (shift (f 0) u) u := fun _ _ => line _ _
  have eq := (paired (linearCurve hu w v b z) g).unique (backward_exact (f 0) u w v b z g)
  simpa [inner] using eq

structure Direction (m k n h : ℕ) where
  x : Mat m k
  gamma : Vec k
  beta : Vec k
  w₁ : Mat n k
  b₁ : Vec n
  w₂ : Mat k h
  b₂ : Vec k

def perturb (a : Inputs m k n h) (d : Direction m k n h) (r : ℝ) :=
  { a with x := shift a.x d.x r
           gamma := slide a.gamma d.gamma r
           beta := slide a.beta d.beta r
           w₁ := shift a.w₁ d.w₁ r
           b₁ := slide a.b₁ d.b₁ r
           w₂ := shift a.w₂ d.w₂ r
           b₂ := slide a.b₂ d.b₂ r }

@[simp] private theorem origin (a : Inputs m k n h) (d : Direction m k n h) :
    perturb a d 0 = a := by
  simp [perturb]

def NormContract (p : Layers m k n h) (c : Config) (a : Inputs m k n h)
    (d : Direction m k n h) : Prop :=
  ∃ dn, Tangent (fun r => (normalize p c (perturb a d r)).y) dn ∧ ∀ g,
    let s := normalize p c a
    let q := p.normBack c.rms c.centered g a.x (if c.rms then none else some s.mean) s.inv a.gamma
    pair g dn = pair q.dx d.x + inner q.dgamma d.gamma +
      inner (if c.rms then 0 else q.dbeta) d.beta

def ActContract (p : Layers m k n h) (act : Activation) (z : Mat m n) : Prop :=
  ∀ f dz, f 0 = z → Tangent f dz →
    ∃ dv, Tangent (fun r => p.act act (f r)) dv ∧
      ∀ g, pair g dv = pair (p.actBack act g z) dz

def loss (a : Inputs m k n h) (r : Result m k n h) :=
  pair a.g r.y + pair a.residual (r.returnedNorm.getD 0) + inner a.gb (r.returnedB.getD 0)

def dot (r : Result m k n h) (d : Direction m k n h) :=
  pair r.dx d.x + inner r.dgamma d.gamma + inner (r.dbeta.getD 0) d.beta +
    pair (r.dw₁.getD 0) d.w₁ + inner (r.db₁.getD 0) d.b₁ +
    pair (r.dw₂.getD 0) d.w₂ + inner (r.db₂.getD 0) d.b₂

@[simp] private theorem slide_empty (r : ℝ) : slide (0 : Vec n) 0 r = 0 := by
  funext j
  simp [slide]

private theorem pair_add (x y z : Mat m k) : pair (x + y) z = pair x z + pair y z := by
  simp [pair, add_mul, Finset.sum_add_distrib]

private theorem mask (b : Bool) (x v : Mat m n) (hv : b = false → v = 0) :
    pair ((if b then some x else none).getD 0) v = pair x v := by
  cases b
  · simp [hv, pair]
  · rfl

set_option maxHeartbeats 1500000 in
theorem derivative (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (p : Layers m k n h) (c : Config) (a : Inputs m k n h) (d : Direction m k n h)
    (safe : ¬ missing c) (hw₁ : c.dw₁ = false → d.w₁ = 0) (hw₂ : c.dw₂ = false → d.w₂ = 0)
    (hn : NormContract p c a d) (ha : ActContract p c.act (preAct p c a)) :
    HasDerivAt (fun r => loss a (python p t₁ t₂ c (perturb a d r)))
      (dot (python p t₁ t₂ c a) d) 0 := by
  have he (x : Inputs m k n h) := (correct_iff h₁ h₂ p c x).mpr safe
  simp only [he]
  obtain ⟨dn, normT, normAdj⟩ := hn
  obtain ⟨dz, fc₁, adj₁⟩ := affine normT a.w₁ d.w₁
    (if c.bias = .off then 0 else a.b₁) (if c.bias = .off then 0 else d.b₁)
  have hz : Tangent (fun r => preAct p c (perturb a d r)) dz := by
    by_cases b : c.bias = .off <;> simpa [preAct, perturb, b] using fc₁
  obtain ⟨dv, actT, actAdj⟩ := ha _ dz (by simp) hz
  obtain ⟨dy, fc₂, adj₂⟩ := affine actT a.w₂ d.w₂
    (if c.bias = .applied then a.b₂ else 0) (if c.bias = .applied then d.b₂ else 0)
  have hy : Tangent (fun r => (reference p c (perturb a d r)).y) dy := by
    by_cases b : c.bias = .applied <;> simpa [reference, perturb, b] using fc₂
  have aux : HasDerivAt
      (fun r => pair a.residual ((reference p c (perturb a d r)).returnedNorm.getD 0))
      (pair (if c.aux then a.residual else 0) dn) 0 := by
    cases b : c.aux
    · simp [reference, b, pair]
      exact hasDerivAt_const _ _
    · simpa [reference, b] using paired normT a.residual
  have ret : HasDerivAt
      (fun r => inner a.gb ((reference p c (perturb a d r)).returnedB.getD 0))
      (inner (if c.bias = .returned then a.gb else 0) d.b₂) 0 := by
    by_cases b : c.bias = .returned
    · simp only [reference, perturb, b, ↓reduceIte, Option.getD_some, inner]
      exact HasDerivAt.fun_sum fun j _ => (line (a.b₂ j) (d.b₂ j)).const_mul _
    · simp [reference, b, inner]
      exact hasDerivAt_const _ _
  suffices dot (reference p c a) d =
      pair a.g dy + pair (if c.aux then a.residual else 0) dn +
        inner (if c.bias = .returned then a.gb else 0) d.b₂ by
    rw [this]
    exact ((paired hy a.g).fun_add aux).fun_add ret
  simp only [origin] at adj₁ adj₂
  rw [adj₂, actAdj, adj₁]
  let g := p.actBack c.act (dX a.g a.w₂) (preAct p c a)
  have normEq := normAdj (dX g a.w₁ + if c.aux then a.residual else 0)
  simp only [dot, reference, mask _ _ _ hw₁, mask _ _ _ hw₂]
  rw [pair_add] at normEq
  cases hr : c.rms <;> cases c.bias <;>
    simp [g, inner, hr] at normEq ⊢ <;> rw [← normEq] <;> ring

#print axioms derivative

end NormMLP
