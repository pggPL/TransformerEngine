-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import MHAParallel
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset

namespace MHAParallel.Rounding

variable {p : Nat} {V : Type}

structure Target (p : Nat) where
  exactPart : Fin p → ℝ
  localError : Fin p → ℝ
  collectiveError : ℝ

def Target.total (z : Target p) := ∑ i, z.exactPart i
def Target.budget (z : Target p) := z.collectiveError + ∑ i, z.localError i

structure Estimate (c : Mode) (n : Net (Shards p V)) (r : Fin p) (read : V → ℝ)
    (slice : Fin p → V → V) (x : Shards p V) (z : Target p) : Prop where
  part : ∀ i, |read (if c.sp then slice r (x i) else x i) - z.exactPart i| ≤ z.localError i
  reduce : c.sp = false →
    |read (n.reduce x r) - ∑ i, read (x i)| ≤ z.collectiveError
  scatter : c.sp = true →
    |read (n.scatter x r) - ∑ i, read (slice r (x i))| ≤ z.collectiveError

variable {c : Mode} {n : Net (Shards p V)} {r : Fin p} {read : V → ℝ}
  {slice : Fin p → V → V} {x : Shards p V} {z : Target p}

theorem Estimate.bound (h : Estimate c n r read slice x z) :
    |read (combine n c x r) - z.total| ≤ z.budget := by
  let a := fun i => read (if c.sp then slice r (x i) else x i)
  refine (abs_sub_le _ (∑ i, a i) _).trans (add_le_add ?_ ?_)
  · cases t : c.sp
    · simpa [a, combine, t] using h.reduce t
    · simpa [a, combine, t] using h.scatter t
  · rw [Target.total, ← Finset.sum_sub_distrib]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => h.part i)

variable [Add V] (k : Local (Shards p V)) (a : Inputs (Shards p V))

def context (n : Net (Shards p V)) (c : Mode) :=
  let norm := if c.pre then k.norm a.x else a.x
  k.attend (k.first (full n c norm)) (used c.cross (k.kv (full n c a.enc)))

def upstream (n : Net (Shards p V)) (c : Mode) := k.rowBack (full n c a.dy)

theorem projected (y dx de : Target p) (extraError : ℝ)
    (row : Estimate c n r read slice (k.row (context k a n c)) y)
    (first : Estimate c n r read slice (k.firstBack (k.firstGrad (upstream k a n c))) dx)
    (kv : c.cross → Estimate c n r read slice (k.kvBack (k.kvGrad (upstream k a n c))) de)
    (add : c.pre → c.extra → ∀ u, |read (u + a.extra r) - (read u + read (a.extra r))| ≤
      extraError) :
    let o := observed n k c a
    |read (o.y r) - y.total| ≤ y.budget ∧
    (c.cross → ∃ g : Shards p V, o.de = some g ∧ |read (g r) - de.total| ≤ de.budget) ∧
    (c.pre = false → |read (o.dx r) - dx.total| ≤ dx.budget) ∧
    (c.pre → ∃ g : Shards p V, o.dn = some g ∧
      |read (g r) - (dx.total + if c.extra then read (a.extra r) else 0)| ≤
        dx.budget + if c.extra then extraError else 0) := by
  rw [routes]
  refine ⟨row.bound, ?_, ?_, ?_⟩
  · intro h
    exact ⟨_, by simp [reference, used, h, upstream], (kv h).bound⟩
  · intro h
    simpa [reference, h, upstream] using first.bound
  · intro h
    let d := combine n c (k.firstBack (k.firstGrad (upstream k a n c)))
    refine ⟨if c.extra then d + a.extra else d, by simp [reference, used, h, d, upstream], ?_⟩
    cases u : c.extra
    · simpa using first.bound
    · simp only [ite_true, Pi.add_apply]
      refine (abs_sub_le _ (read (d r) + read (a.extra r)) _).trans ?_
      rw [add_sub_add_right_eq_sub, add_comm dx.budget]
      exact add_le_add (add h u _) first.bound

#print axioms Estimate.bound
#print axioms projected
end MHAParallel.Rounding
