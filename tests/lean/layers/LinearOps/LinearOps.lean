-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOps

namespace LinearOps
open TELinear Joint LinearState

variable {m n k : ℕ} {t : Tex n k}

private theorem separate (x : Mat m k) (w : Mat n k) (b : Vec n) :
    plusBias (forward x w 0) b = forward x w b := by
  funext i j
  simp [plusBias, forward]

def overwriteWrite (c : Flags) := c.dw && c.main && c.overwrite

theorem values (ht : TexContracts t) (c : Flags) (a : Inputs m n k)
    (q : Quantizers m n k) (old : Mat n k) :
    extracted t c a q old =
      if overwriteWrite c then
        {reference c a q old with dw := some (delta c a q), marked := false, aliasesMain := true}
      else reference c a q old := by
  split <;> rename_i h <;> unfold overwriteWrite at h <;> apply Result.ext <;>
    simp only [extracted, reference, Flags.hasBias, Flags.reuse, chose, grad,
      delta, ht.tn, ht.nn, ht.nt, ht.adds, ht.reduce, exactOps, Option.getD_none,
      Option.getD_some, add_zero, separate] <;> grind

theorem main_write (ht : TexContracts t) (c : Flags) (a : Inputs m n k)
    (q : Quantizers m n k) (old : Mat n k) :
    (extracted t c a q old).main = (reference c a q old).main := by
  rw [values ht]
  split <;> rfl

theorem protocol_iff (ht : TexContracts t) (c : Flags) (a : Inputs m n k)
    (q : Quantizers m n k) (old : Mat n k) :
    extracted t c a q old = reference c a q old ↔ overwriteWrite c = false := by
  rw [values ht]
  cases h : overwriteWrite c
  · simp
  · simp only [↓reduceIte, Bool.true_eq_false, iff_false]
    intro he
    have := congrArg Result.aliasesMain he
    contradiction

def autogradMain (priorAlias : Bool) (o : Result m n k) :=
  if priorAlias then o.main + o.dw.getD 0 else o.main

theorem repeated_overwrite (ht : TexContracts t) (c : Flags) (a b : Inputs m n k)
    (q : Quantizers m n k) (old : Mat n k) (retained : Bool)
    (h : overwriteWrite c = true) (nz : delta c b q ≠ 0) :
    let first := extracted t c a q old
    let second := extracted t c b q first.main
    autogradMain (retained && first.aliasesMain) second = delta c b q ↔ retained = false := by
  have flags := h
  simp [overwriteWrite] at flags
  obtain ⟨⟨dw, main⟩, over⟩ := flags
  cases retained <;> simp [values ht, h, autogradMain, reference, dw, main, over, nz]

def Result.dot (o : Result m n k) (c : Flags) (u : Mat m k) (v : Mat n k) (z : Vec n) :=
  pair (o.dx.getD 0) u + pair (if c.main then o.main else o.dw.getD 0) v +
    ∑ j, (o.bias.getD 0) j * z j

theorem derivative (ht : TexContracts t) (c : Flags) (a : Inputs m n k)
    (q : Quantizers m n k) (plain : c.fp8 = false) (u : Mat m k) (v : Mat n k) (z : Vec n)
    (hx : c.dx = false → u = 0) (hw : c.dw = false → v = 0)
    (hb : c.trainB = false → z = 0) :
    HasDerivAt (fun r : ℝ => pair a.g (extracted t c
      {a with x := fun i j => a.x i j + r * u i j
              w := fun i j => a.w i j + r * v i j
              b := fun j => a.b j + r * z j} q 0).y)
      ((extracted t c a q 0).dot c u v z) 0 := by
  have y (p : Inputs m n k) : (extracted t c p q 0).y =
      forward p.x p.w (if c.hasBias then p.b else 0) := by
    rw [values ht]
    split <;> simp [reference, plain]
  have x : pair ((extracted t c a q 0).dx.getD 0) u = pair (dX a.g a.w) u := by
    rw [values ht]
    cases h : c.dx
    · simp [hx h, pair]
    · split <;> simp [reference, grad, Flags.reuse, chose, plain, h]
  have w : pair (if c.main then (extracted t c a q 0).main
      else (extracted t c a q 0).dw.getD 0) v = pair (dW a.g a.x) v := by
    cases d : c.dw
    · simp [hw d, pair]
    · rw [values ht]
      cases e : c.main <;> cases f : c.overwrite <;>
        simp [overwriteWrite, reference, delta, Flags.reuse, grad, chose, plain, d, e, f]
  have b : (∑ j, (extracted t c a q 0).bias.getD 0 j * z j) =
      ∑ j, db a.g j * (if c.hasBias then z j else 0) := by
    cases h : c.trainB
    · simp [hb h]
    · rw [values ht]
      split <;> cases e : c.hasBias <;> simp [reference, chose, h, e]
  unfold Result.dot
  rw [x, w, b]
  simp only [y]
  have proof := backward_exact a.x u a.w v (if c.hasBias then a.b else 0)
    (if c.hasBias then z else 0) a.g
  cases e : c.hasBias <;> (simp [e] at proof ⊢; exact proof)

#print axioms values
#print axioms main_write
#print axioms protocol_iff
#print axioms repeated_overwrite
#print axioms derivative
end LinearOps
