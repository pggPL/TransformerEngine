-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPJoined

namespace NormMLP.Joined
open Joint (Tex TexContracts)
open TELinear NormMeta

def build (c : Request) : Public.Build :=
  ⟨false, c.delay, false, false, false, false, true, false, false, false, false, false⟩

def dimensions (c : Request) : Public.Layout :=
  ⟨false, false, false, false, c.bias, c.returnB, true, false, false, c.gated⟩

def config (c : Request) : Config :=
  { act := if c.gated then .swiglu else .relu
    bias := if c.bias then (if c.returnB then .returned else .applied) else .off
    aux := true
    rms := false
    centered := false
    checkpoint := false
    biasGelu := false
    dw₁ := c.w1
    dw₂ := c.w2 }

def schedule (c : Request) : Schedule :=
  ⟨c.w1, c.w2, c.fuse, c.delay, c.first, c.force1, c.force2, c.warm⟩

def eligible (c : Request) : Bool := !c.fuse && !c.delay

def safe (c : Request) : Prop :=
  (c.delay → c.w1 ∧ c.w2) ∧ (c.bias → ¬c.returnB → c.w2)

theorem binding (c : Request) :
    run c = ⟨config c, schedule c, eligible c, Public.layout (dimensions c)⟩ := by
  cases b : c.gated <;> simp [run, config, schedule, eligible, Public.public_layout,
    Public.parameters, dimensions, b]

theorem destination (c : Request) :
    writes c = detected (run c).schedule := by
  rw [binding]
  simp [writes, schedule, detected]
  grind

theorem profiles (c : Request) (d : Dimensions) :
    visible c d =
      if eligible c then some (realSlots (config c) d, fakeSlots (config c) d) else none := by
  cases b : c.bias <;> cases r : c.returnB <;> cases g : c.gated <;>
    simp [visible, binding, realSlots, fakeSlots, gated, config, b, r, g]

variable {m k n h : ℕ} {t₁ : Tex n k} {t₂ : Tex k h}

theorem correct_iff (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (p : Layers m k n h) (c : Request) (a : Inputs m k n h) :
    (writes c).success ∧ python p t₁ t₂ (run c).cfg a = reference p (config c) a ↔ safe c := by
  rw [destination, binding, scheduling]
  simp [NormMLP.correct_iff h₁ h₂, safe, missing, expected, config, schedule]
  grind

def compatible (c : Request) : UpdateProfile :=
  ⟨config c, rfl, rfl, rfl, by cases g : c.gated <;> simp [config, g], by simp [config]⟩

theorem joint (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (p : Layers m k n h) (c : Request) (a : Inputs m k n h)
    (d : Direction m k n h) (u : Mat n k) (v : Mat k h)
    (ok : safe c) (hw₁ : c.w1 = false → d.w₁ = 0) (hw₂ : c.w2 = false → d.w₂ = 0)
    (hn : NormContract p (config c) a d)
    (ha : ActContract p (config c).act (preAct p (config c) a)) :
    let plan := run c
    let out := python p t₁ t₂ plan.cfg a
    Public.accepted (build c) ∧ plan.layout = Public.parameters (dimensions c) ∧
    plan.compiled = eligible c ∧ writes c = expected (schedule c) ∧
    (writes c).success ∧ out = reference p (config c) a ∧
    (∀ dim, visible c dim = if plan.compiled then
      some (realSlots plan.cfg dim, realSlots plan.cfg dim) else none) ∧
    HasDerivAt (fun r => loss a (python p t₁ t₂ plan.cfg (perturb a d r)))
      (dot (delivered plan.schedule u v out) d) 0 := by
  obtain ⟨done, values⟩ := (correct_iff h₁ h₂ p c a).mpr ok
  dsimp only
  refine ⟨(Public.valid_iff_python _).mp ?_, ?_, ?_, ?_, done, values, ?_, ?_⟩
  · simp [Public.ValidConfig, build]
  · simp [binding, Public.public_layout]
  · simp [binding]
  · simp [destination, binding, scheduling]
  · intro dim
    simp [profiles, binding]
    rfl
  · rw [binding] at values ⊢
    rw [destination, binding] at done
    exact delivered_derivative h₁ h₂ p (compatible c) a d (schedule c) u v rfl rfl done
      ((NormMLP.correct_iff h₁ h₂ p (config c) a).mp values) hw₁ hw₂ hn ha

#print axioms binding
#print axioms destination
#print axioms profiles
#print axioms correct_iff
#print axioms joint
end NormMLP.Joined
