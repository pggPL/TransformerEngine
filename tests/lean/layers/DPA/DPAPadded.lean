-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPAPadded

namespace Pad

theorem pad_iff (c : Support) :
    decision c = (!c.equal && !(c.fp8 && c.active && c.packed) &&
      ((c.largerFused && !c.fused) || (c.largerFlash && !c.largerFused && !c.flash))) := by
  simp only [decision]
  grind

theorem cache_hit (c : Cache) :
    history c = !(c.invalidate || c.packed || c.training || c.backend) := by
  simp only [history]
  grind

def valueWidth (c : Public) := if c.equal then 64 else if c.left then 128 else 32

def reference (c : Public) : Route :=
  let v := valueWidth c
  let common := max 64 v
  let q := if c.pad then common else 64
  ⟨q, q, if c.pad then common else v, v, c.pad && v != 64, c.maximum⟩

theorem routing (c : Public) : dispatch c = reference c := by
  rcases c with ⟨a,b,c,d,e,f⟩
  cases a <;> cases b <;> cases c <;> cases d <;> rfl

variable {T R : Type}

abbrev Row (T : Type) := Nat → T

def crop [Zero T] (n : Nat) (x : Row T) : Row T := fun i => if i < n then x i else 0

def dot [Zero R] [Add R] (p : T → T → R) (x y : Row T) : Nat → R
  | 0 => 0
  | n + 1 => dot p x y n + p (x n) (y n)

variable [Zero T] [Zero R] [Add R] (p : T → T → R) (addZero : ∀ t : R, t + 0 = t)
include addZero

theorem padded_pair (z : ∀ t, p 0 t = 0)
    (x y : Row T) {n m : Nat} (hm : n ≤ m) :
    dot p (crop n x) y m = dot p x y n := by
  have same : ∀ k, k ≤ n → dot p (crop n x) y k = dot p x y k := by
    intro k hk
    induction k with
    | zero => rfl
    | succ k ih =>
      rw [dot, dot, ih (by omega)]
      simp [crop, show k < n by omega]
  induction m with
  | zero =>
    have : n = 0 := by omega
    subst n
    rfl
  | succ k ih =>
    by_cases hk : n ≤ k
    · rw [dot, ih hk]
      simp [crop, Nat.not_lt_of_ge hk, z, addZero]
    · have : k+1 = n := by omega
      rw [this, same n (Nat.le_refl n)]

theorem similarity (z : ∀ t, p 0 t = 0)
    (q k : Row T) (c : Public) :
    dot p (crop 64 q) (crop 64 k) (dispatch c).q = dot p q k 64 := by
  have width : 64 ≤ (dispatch c).q := by
    rw [routing]
    simp [reference]
    split <;> omega
  rw [padded_pair p addZero z _ _ width]
  have same : ∀ i, i ≤ 64 → dot p q (crop 64 k) i = dot p q k i := by
    intro i hi
    induction i with
    | zero => rfl
    | succ i ih =>
      rw [dot, dot, ih (by omega)]
      simp [crop, show i < 64 by omega]
  exact same _ (by decide)

theorem trim_adjoint (z : ∀ t, p 0 t = 0)
    (g y : Row T) (c : Public) :
    dot p (crop (dispatch c).keep g) y (dispatch c).v = dot p g y (valueWidth c) := by
  rw [routing]
  apply padded_pair p addZero z
  simp [reference]
  split <;> omega

#print axioms pad_iff
#print axioms cache_hit
#print axioms routing
#print axioms similarity
#print axioms trim_adjoint

end Pad
