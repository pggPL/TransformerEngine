-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormCorrectnessSupport
import ExtractedNormMLPCorrectness
import NormMLPParallel

namespace NormMLP
open NormMeta

structure Profile extends Config where
  uncentered : centered = false
  direct : checkpoint = false
  fusion : biasGelu = true → act = .gelu

theorem metadata (c : Profile) (d : Dimensions) :
    agree (realSlots c.toConfig d) (fakeSlots c.toConfig d) := by rfl

theorem rebuilt (c : Profile) (d : Dimensions) (lookup : String → Slot) :
    (realSlots c.toConfig d).flatMap payload = (fakeSlots c.toConfig d).flatMap payload ∧
    (realSlots c.toConfig d).map (restore lookup) =
      (fakeSlots c.toConfig d).map (restore lookup) :=
  boundary (metadata c d) lookup

#print axioms metadata
#print axioms rebuilt

def mainWrite (s : Schedule) (train force : Bool) : Write :=
  if s.fuse && train then
    if s.first || force then .assign else .add
  else .keep

def ordinaryWrite (s : Schedule) (train : Bool) : Write :=
  if !s.fuse && train then
    if s.warm then .add else .assign
  else .keep

def expected (s : Schedule) : Outcome :=
  let ok := !s.delay || (s.dw₁ && s.dw₂)
  let m₁ := mainWrite s s.dw₁ s.overwrite₁
  let m₂ := mainWrite s s.dw₂ s.overwrite₂
  { success := ok
    queued := if s.delay then s.dw₁.toNat + s.dw₂.toNat else 0
    hooks := if ok && s.delay then 1 else 0
    ret₁ := s.dw₁ && !s.delay && !s.fuse
    ret₂ := s.dw₂ && !s.delay && !s.fuse
    early₁ := if s.delay then .keep else m₁
    early₂ := if s.delay then .keep else m₂
    main₁ := m₁
    main₂ := m₂
    ordinary₁ := if ok then ordinaryWrite s s.dw₁ else .keep
    ordinary₂ := if ok then ordinaryWrite s s.dw₂ else .keep }

theorem scheduling (s : Schedule) : detected s = expected s := by
  rcases s with ⟨a,b,c,d,e,f,g,h⟩
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> rfl

theorem queue_fails_iff (s : Schedule) :
    (detected s).success = false ↔ s.delay = true ∧ (s.dw₁ = false ∨ s.dw₂ = false) := by
  rw [scheduling]
  cases h : s.dw₁ <;> simp [expected, h]

theorem no_early_main (s : Schedule) (delayed : s.delay = true) :
    (detected s).early₁ = .keep ∧ (detected s).early₂ = .keep := by
  simp [scheduling, expected, delayed]

theorem partial_write (s : Schedule) (fail : (detected s).success = false)
    (fuse : s.fuse = true) (train : s.dw₁ ≠ s.dw₂) :
    (detected s).early₁ = .keep ∧ (detected s).early₂ = .keep ∧
      ((detected s).main₁ ≠ .keep ↔ s.dw₁ = true) ∧
      ((detected s).main₂ ≠ .keep ↔ s.dw₂ = true) ∧
      (detected s).hooks = 0 := by
  have delay := ((queue_fails_iff s).mp fail).1
  rw [scheduling]
  cases h : s.dw₁ <;> cases g : s.dw₂ <;>
    simp [expected, mainWrite, fuse, delay, h, g] at train ⊢ <;> split <;> simp

#print axioms scheduling
#print axioms partial_write
#print axioms queue_fails_iff
#print axioms no_early_main


open Joint TELinear

def contribution {T : Type} [AddCommGroup T] (s : Schedule) (force : Bool)
    (main ordinary : Write) (old : T) (delta : Option T) : Option T :=
  let reuse := if s.fuse then !(s.first || force) else s.warm
  let stored := match (if s.fuse then main else ordinary) with
    | .keep => none
    | .assign => delta
    | .add => delta.map (old + ·)
  if reuse then stored.map (· - old) else stored

private theorem update {T : Type} [AddCommGroup T] (s : Schedule) (force train : Bool)
    (old : T) (delta : Option T) (frozen : train = false → delta = none) :
    contribution s force (mainWrite s train force) (ordinaryWrite s train) old delta =
      delta := by
  cases train
  · simp [contribution, mainWrite, ordinaryWrite, frozen]
  · cases h : s.fuse
    · cases hw : s.warm <;> cases delta <;>
        simp [contribution, ordinaryWrite, h, hw]
    · cases hr : s.first || force <;> cases delta <;>
        simp only [contribution, mainWrite, ordinaryWrite, h, hr] <;> simp

variable {m k n h : ℕ} {t₁ : Tex n k} {t₂ : Tex k h}

def delivered (s : Schedule) (u : Mat n k) (v : Mat k h) (r : Result m k n h) :=
  let o := detected s
  { r with dw₁ := contribution s s.overwrite₁ o.main₁ o.ordinary₁ u r.dw₁
           dw₂ := contribution s s.overwrite₂ o.main₂ o.ordinary₂ v r.dw₂ }

structure UpdateProfile extends Config where
  layerNorm : rms = false
  uncentered : centered = false
  auxiliary : aux = true
  kind : act = .gelu ∨ act = .relu ∨ act = .swiglu
  fusion : biasGelu = true → act = .gelu

theorem delivered_derivative (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (p : Layers m k n h) (c : UpdateProfile) (a : Inputs m k n h) (d : Direction m k n h)
    (s : Schedule) (u : Mat n k) (v : Mat k h)
    (sync₁ : s.dw₁ = c.dw₁) (sync₂ : s.dw₂ = c.dw₂) (ok : (detected s).success = true)
    (safe : ¬ missing c.toConfig) (hw₁ : c.dw₁ = false → d.w₁ = 0)
    (hw₂ : c.dw₂ = false → d.w₂ = 0)
    (hn : NormContract p c.toConfig a d) (ha : ActContract p c.act (preAct p c.toConfig a)) :
    HasDerivAt (fun r => loss a (python p t₁ t₂ c.toConfig (perturb a d r)))
      (dot (delivered s u v (python p t₁ t₂ c.toConfig a)) d) 0 := by
  have freeze₁ : s.dw₁ = false → (python p t₁ t₂ c.toConfig a).dw₁ = none := by
    rw [sync₁]
    intro h
    simp [python, h]
    cases c.bias <;> rfl
  have freeze₂ : s.dw₂ = false → (python p t₁ t₂ c.toConfig a).dw₂ = none := by
    rw [sync₂]
    intro h
    simp [python, h]
    cases c.bias <;> rfl
  rw [scheduling] at ok
  change (!s.delay || (s.dw₁ && s.dw₂)) = true at ok
  simp only [delivered, scheduling, expected, ok, ↓reduceIte,
    update s _ _ u _ freeze₁, update s _ _ v _ freeze₂]
  exact derivative h₁ h₂ p c.toConfig a d safe hw₁ hw₂ hn ha

#print axioms delivered_derivative

end NormMLP
