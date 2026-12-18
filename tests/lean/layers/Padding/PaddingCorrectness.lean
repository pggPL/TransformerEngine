-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Padding
import ExtractedPaddingCorrectness
import Mathlib.Algebra.BigOperators.Group.List.Basic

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
