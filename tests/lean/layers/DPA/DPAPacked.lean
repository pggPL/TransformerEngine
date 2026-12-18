-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPAPacked

namespace PackedDPA

def ValidConfig (c : Inputs) : Prop :=
  (c.query ∧ c.key ∧ c.value ∧ ¬c.qkv ∧ ¬c.kv) ∨
    (¬c.key ∧ ¬c.value ∧
      ((c.qkv ∧ ¬c.kv ∧ ¬c.query) ∨ (c.kv ∧ ¬c.qkv ∧ c.query)) ∧
      ¬c.inference ∧ ¬c.wrongAxis ∧ ¬c.wrongRank ∧ ¬c.wrongCount ∧ ¬c.wrongStep)

theorem admission (c : Inputs) : ValidConfig c ↔ accepts c := by
  simp only [ValidConfig, accepts]
  grind (splits := 20)

def reuse (c : Buffers) := !c.differentStorage && !c.differentStride && !c.shifted

def range (c : Buffers) : Nat := if c.qkv then 3 else 2

theorem reconstruction (c : Buffers) (h d s : Nat) :
    join c h d s =
      if reuse c then .view ((if c.inner then d else h) * s)
      else .copy (List.range (range c)) := by
  rcases c with ⟨a,b,c,d,e,f⟩
  cases a <;> cases b <;> cases d <;> cases e <;> cases f <;> rfl

def span (c : Buffers) (h d : Nat) : Nat := if c.inner then d else h * d

def Correct (c : Buffers) (h d s : Nat) : Prop :=
  match join c h d s with
  | .copy lanes => lanes = List.range (range c)
  | .view pitch =>
    ∀ (cells : Nat → Nat) i z, i < range c →
      cells (i * pitch + z) = cells (i * span c h d + z)

theorem alias_iff (c : Buffers) (h d s : Nat) (heads : 0 < h) (width : 0 < d) :
    Correct c h d s ↔ ¬reuse c ∨ s = (if c.inner then 1 else d) := by
  unfold Correct
  rw [reconstruction]
  by_cases copy : reuse c = true
  · simp only [copy, ↓reduceIte, not_true_eq_false, false_or]
    constructor
    · intro he
      have step := he id 1 0 (by unfold range; split <;> decide)
      cases a : c.inner
      · apply Nat.eq_of_mul_eq_mul_left heads
        simpa [span, a] using step
      · apply Nat.eq_of_mul_eq_mul_left width
        simpa [span, a] using step
    · intro hs cells i z _
      cases a : c.inner <;> simp [span, hs, a]
  · simp [copy]

theorem singleton_KV :
    let c : Buffers := ⟨false, false, true, false, false, false⟩
    join c 1 1 2 = .view 2 ∧ ¬Correct c 1 1 2 := by
  dsimp only
  rw [alias_iff _ _ _ _ (by decide) (by decide)]
  decide

#print axioms admission
#print axioms reconstruction
#print axioms alias_iff
#print axioms singleton_KV

end PackedDPA
