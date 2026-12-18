-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Padding
import ExtractedPaddingCorrectness
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Ring

namespace RowLayout

variable {α R : Type} [Zero α] [AddMonoid R] (dot : α → α → R)
noncomputable def pair (x y : List α) := (x.zipWith dot y).sum
noncomputable def pairing (x y : Blocks α) := (x.zipWith (pair dot) y).sum

private theorem padded_pair (hz : ∀ y, dot 0 y = 0) (x y : List α) (n : Nat) :
    pair dot (x ++ List.replicate n 0) y = pair dot x (y.take x.length) := by
  induction x generalizing y with
  | nil =>
    induction n generalizing y with
    | zero => simp [pair]
    | succ n ih =>
      cases y <;> simp [pair, List.replicate_succ, hz] at ih ⊢
      apply ih
  | cons a xs ih =>
    cases y with
    | nil => simp [pair]
    | cons b ys => simpa [pair] using congrArg (dot a b + ·) (ih ys)

theorem adjoints (hz : ∀ y, dot 0 y = 0) (kernel : Op → List Nat → Blocks α → Blocks α)
    (a : Nat) (h : Contract kernel a) (x g : Blocks α) (same : Bool) :
    let sizes := x.map List.length
    let p := padPlan same true true
    let u := trimPlan same true true
    pairing dot (kernel p.1 sizes x) g = pairing dot x (kernel p.2 sizes g) ∧
    pairing dot (kernel u.2 sizes x) g = pairing dot x (kernel u.1 sizes g) := by
  rw [(routes same true true).1, (routes same true true).2]
  cases same <;> simp [h.identity, h.pad, h.trim]
  induction x generalizing g with
  | nil => simp [pairing, extend, restrictRows]
  | cons xs rest ih =>
    cases g with
    | nil => simp [pairing, restrictRows]
    | cons ys gs =>
      simp only [pairing, extend, restrictRows, List.map_cons, List.zipWith_cons_cons,
        List.sum_cons, padded_pair dot hz] at ih ⊢
      rw [ih]

namespace Derivative

variable {V : Type} [Add V] [SMul ℝ V]

noncomputable def move (t : ℝ) (x u : List V) := x.zipWith (fun a b => a + t • b) u
noncomputable def shift (t : ℝ) (x u : Blocks V) := x.zipWith (move t) u

private theorem fixed (t : ℝ) (x u : Blocks V) (hu : x.map List.length = u.map List.length) :
    (shift t x u).map List.length = x.map List.length := by
  induction x generalizing u with
  | nil => simp [shift]
  | cons a xs ih =>
    cases u with
    | nil => simp at hu
    | cons b us =>
      simp only [List.map_cons, List.cons.injEq] at hu
      simp only [shift, move, List.zipWith_cons_cons, List.map_cons, List.length_zipWith,
        hu.1, min_self]
      exact congrArg _ (ih _ hu.2)

variable (prod : V → V → ℝ)
  (linear : ∀ x u y t, prod (x + t • u) y = prod x y + t * prod u y)
  (symm : ∀ x y, prod x y = prod y x)

include linear in
private theorem rows (t : ℝ) (x u y : List V) (hu : x.length = u.length) :
    pair prod (move t x u) y = pair prod x y + t * pair prod u y := by
  induction x generalizing u y with
  | nil => cases u <;> simp [pair, move] at *
  | cons a xs ih =>
    cases u with
    | nil => simp at hu
    | cons b us =>
      cases y with
      | nil => simp [pair]
      | cons c ys =>
        have h := ih us ys (by simpa using hu)
        simp only [move, pair, List.zipWith_cons_cons, List.sum_cons, linear] at h ⊢
        rw [h]
        ring

include linear in
private theorem shifted (x u y : Blocks V) (hu : x.map List.length = u.map List.length) :
    HasDerivAt (fun t => pairing prod (shift t x u) y) (pairing prod u y) 0 := by
  have move_eq (t : ℝ) :
      pairing prod (shift t x u) y = pairing prod x y + t * pairing prod u y := by
    induction x generalizing u y with
    | nil => cases u <;> simp [pairing, shift] at *
    | cons a xs ih =>
      cases u with
      | nil => simp at hu
      | cons b us =>
        cases y with
        | nil => simp [pairing]
        | cons c ys =>
          simp only [List.map_cons, List.cons.injEq] at hu
          have h := ih us ys hu.2
          simp only [pairing, shift, List.zipWith_cons_cons, List.sum_cons,
            rows prod linear t a b c hu.1] at h ⊢
          rw [h]
          ring
  simp only [move_eq]
  simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const (pairing prod u y)).const_add (pairing prod x y))

omit [Add V] [SMul ℝ V] in
include symm in
private theorem commute (x y : Blocks V) : pairing prod x y = pairing prod y x := by
  have inner (a b : List V) : pair prod a b = pair prod b a := by
    exact congrArg List.sum (List.zipWith_comm_of_comm symm)
  exact congrArg List.sum (List.zipWith_comm_of_comm inner)

include linear symm in
theorem directional [Zero V] (hz : ∀ y, prod 0 y = 0)
    (k : Op → List Nat → Blocks V → Blocks V) (align : Nat) (hk : Contract k align)
    (x u g y v : Blocks V) (hu : x.map List.length = u.map List.length)
    (hv : y.map List.length = v.map List.length) (same : Bool) :
    let sizes := x.map List.length
    let p := padPlan same true true
    let r := trimPlan same true true
    HasDerivAt (fun t => pairing prod (k p.1 sizes (shift t x u)) g)
      (pairing prod u (k p.2 sizes g)) 0 ∧
    HasDerivAt (fun t => pairing prod (k r.1 sizes (shift t y v)) x)
      (pairing prod v (k r.2 sizes x)) 0 := by
  constructor
  · have f (t : ℝ) := (adjoints prod hz k align hk (shift t x u) g same).1
    simp only [fun t => fixed t x u hu] at f
    simp only [f]
    exact shifted prod linear _ _ _ hu
  · have f (t : ℝ) := (adjoints prod hz k align hk x (shift t y v) same).2
    have e (t : ℝ) :
        pairing prod (k (trimPlan same true true).1 (x.map List.length) (shift t y v)) x =
        pairing prod (shift t y v) (k (trimPlan same true true).2 (x.map List.length) x) := by
      rw [commute prod symm _ x, ← f t, commute prod symm]
    simp only [e]
    exact shifted prod linear _ _ _ hv

#print axioms directional
end Derivative

#print axioms adjoints
end RowLayout

namespace RowMetadata
open LinearMeta

def expected (padding same grad dx : Bool) (sizes pads : List Nat) (w d : Nat)
    (t : DType) (src dy : Slot) : Report :=
  let make := fun groups : List Nat => Slot.plain (dense [groups.sum, w]) t d
  let out := if same then src else make (if padding then pads else sizes)
  let saved := if grad && !same then some (sizes, pads, dx) else none
  let back := if grad && dx then
      if same then dy else make (if padding then sizes else pads)
    else .absent
  ⟨out, saved, back⟩

theorem metadata {k : Children} (hk : Contract k) (p same grad dx : Bool)
    (sizes pads : List Nat) (w d : Nat) (t : DType) (src dy : Slot) :
    (if p then pad else trim) k sizes pads w d t src dy same grad dx =
      expected p same grad dx sizes pads w d t src dy := by
  cases p <;> cases same <;> cases grad <;> cases dx <;>
    simp [pad, trim, hk.pad, hk.trim, hk.alloc, expected]

theorem fake_real {fake real : Children} (hf : Contract fake) (hr : Contract real)
    (p grad dx : Bool) (sizes : List Nat) (a w d : Nat) (t : DType) (src dy : Slot) :
    let pads := sizes.map (RowLayout.padSize a)
    let run := fun k => (if p then pad else trim) k sizes pads w d t src dy (sizes == pads) grad dx
    run fake = run real := by
  simp only [metadata hf, metadata hr]

#print axioms metadata
#print axioms fake_real
end RowMetadata
