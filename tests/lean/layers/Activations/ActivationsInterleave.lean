-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Activations
import ExtractedActivationsInterleave
import Mathlib.Logic.Equiv.Fin.Basic

namespace GLU
open TEActivation

def Plan.tile (p : Plan) := p.left * p.right * p.lane

abbrev Plan.admits (p : Plan) (rows width : ℕ) :=
  0 < p.tile ∧ p.tile ∣ rows * width

def realShapes (rows width size : ℕ) : Option (ℕ × ℕ) :=
  if (forward width size).admits rows width ∧
      (backward width size).admits rows width ∧ (gradient width size).admits rows width then
    some (real width)
  else none

theorem agrees_iff (r w s : ℕ) :
    realShapes r w s = some (fake w) ↔
      let tile := w / (2*s) * (2*s)
      0 < tile ∧ tile ∣ r * w := by
  have comm : 2 * (w / (2*s)) = w / (2*s) * 2 := Nat.mul_comm _ _
  simp [realShapes, Plan.admits, Plan.tile, forward, gradient, backward, comm,
    real, fake, Nat.mul_assoc, and_assoc]

theorem tooWide : realShapes 1 2 2 ≠ some (fake 2) := by
  rw [ne_eq, agrees_iff]
  decide

theorem aligned {r w s : ℕ} (hw : 0 < w) (h : 2*s ∣ w) :
    realShapes r w s = some (fake w) ∧ (forward w s).tile = w := by
  have eq := Nat.div_mul_cancel h
  rw [agrees_iff]
  simp [Plan.tile, forward, Nat.mul_assoc, eq, hw]

def encode (a b s w : ℕ) (h : a*b*s = w) : ((Fin a × Fin b) × Fin s) ≃ Fin w :=
  ((Equiv.prodCongr finProdFinEquiv (Equiv.refl _)).trans finProdFinEquiv).trans (finCongr h)

def transpose (p : Plan) {w : ℕ} (h : p.tile = w) : Equiv.Perm (Fin w) :=
  let target := encode p.right p.left p.lane w (by rw [Nat.mul_comm p.right]; exact h)
  let swap := Equiv.prodCongr (Equiv.prodComm _ _) (Equiv.refl _)
  target.symm.trans (swap.trans (encode p.left p.right p.lane w h))

variable {w s : ℕ}

def sourceOffset (p : Plan) (h : p.tile = w) (hw : 0 < w) (i : ℕ) :=
  (transpose p h ⟨i % w, Nat.mod_lt _ hw⟩).val + w * (i / w)

theorem same_row (h : (forward w s).tile = w) (hw : 0 < w) (i : ℕ) :
    sourceOffset (forward w s) h hw i / w = i / w := by
  unfold sourceOffset
  rw [Nat.add_mul_div_left _ _ hw, Nat.div_eq_of_lt (Fin.isLt _), Nat.zero_add]

theorem crosses_rows :
    realShapes 4 10 2 = some (fake 10) ∧
      sourceOffset (forward 10 2) (w := 8) rfl (by decide) 18 = 20 := by
  rw [agrees_iff]
  decide

theorem reverse_tile (h : (forward w s).tile = w) : (gradient w s).tile = w := by
  unfold Plan.tile forward at h
  unfold Plan.tile gradient
  simp only [Nat.mul_comm 2 (w / (2*s))]
  exact h

theorem inverse (h : (forward w s).tile = w) :
    transpose (gradient w s) (reverse_tile h) = (transpose (backward w s) h).symm := by
  ext i
  rfl

variable {l : ℕ} {S : Type}

def routed (n : Native (Vec w) (Vec l) S) (h : (forward w s).tile = w) :
    Native (Vec w) (Vec l) S :=
  { n with unpack := fun x => x ∘ transpose (forward w s) h
           pack := fun x => x ∘ transpose (gradient w s) (reverse_tile h) }

theorem derivative (n : Native (Vec w) (Vec l) S) (h : (forward w s).tile = w)
    (p : Params) (k : Op) (enabled : k.blocks = true) (x u : Vec w) (dy : Vec l)
    (kernel :
      let a := x ∘ transpose (forward w s) h
      let b := u ∘ transpose (forward w s) h
      HasDerivAt (fun t => dot dy (n.forward k.kernel (shift a b t) none (k.args p)))
        (dot (n.backward k.grad dy a none (k.args p)) b) 0) :
    HasDerivAt (fun t => dot dy (plain (routed n h) p exactQuant (shift x u t) dy k false true).1)
      (dot (plain (routed n h) p exactQuant x dy k false true).2 u) 0 := by
  apply plain_derivative _ _ _ _ _ _ _ (transpose (forward w s) h)
  · intros; rfl
  · intro a i; rfl
  · simpa only [enabled, Bool.and_true, ite_true, routed] using kernel

#print axioms agrees_iff
#print axioms tooWide
#print axioms crosses_rows
#print axioms aligned
#print axioms same_row
#print axioms inverse
#print axioms derivative
end GLU
