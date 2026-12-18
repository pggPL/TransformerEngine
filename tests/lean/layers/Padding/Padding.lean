-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedPadding
import Mathlib.Data.Nat.Basic

namespace RowLayout

theorem size_agreement (a m : Nat) : padSize a m = trimSize a m := by rfl

theorem aligned (a m : Nat) (ha : 0 < a) :
    m ≤ padSize a m ∧ padSize a m < m + a ∧ a ∣ padSize a m := by
  unfold padSize
  have lower := Nat.div_add_mod (m + a - 1) a
  have upper := Nat.mod_lt (m + a - 1) ha
  rw [Nat.mul_comm] at lower
  exact ⟨by omega, by omega, ⟨_, Nat.mul_comm _ a⟩⟩

theorem routes (same grad dx : Bool) :
    padPlan same grad dx =
      (if same then .identity else .pad,
       if grad && dx then (if same then .identity else .trim) else .skip) ∧
    trimPlan same grad dx =
      (if same then .identity else .trim,
       if grad && dx then (if same then .identity else .pad) else .skip) := by
  cases same <;> cases grad <;> cases dx <;> decide

variable {α : Type} [Zero α]
abbrev Blocks (α : Type) := List (List α)

def extend (a : Nat) (xs : Blocks α) :=
  xs.map fun x => x ++ List.replicate (padSize a x.length - x.length) 0

def restrictRows (sizes : List Nat) (xs : Blocks α) :=
  List.zipWith (fun n x => x.take n) sizes xs

theorem row_counts (a : Nat) (ha : 0 < a) (xs : Blocks α) :
    (extend a xs).map List.length = (xs.map List.length).map (trimSize a) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [extend, List.map_cons, List.length_append, List.length_replicate] at *
    rw [ih, Nat.add_sub_of_le (aligned a x.length ha).1, size_agreement]

theorem round_trip (a : Nat) (xs : Blocks α) :
    restrictRows (xs.map List.length) (extend a xs) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change (x ++ _).take x.length :: restrictRows _ (extend a xs) = _
    rw [ih, List.take_left]

variable (kernel : Op → List Nat → Blocks α → Blocks α) (a : Nat)
structure Contract : Prop where
  identity : ∀ s x, kernel .identity s x = x
  pad : ∀ x, kernel .pad (x.map List.length) x = extend a x
  trim : ∀ s x, kernel .trim s x = restrictRows s x

theorem forward_backward (h : Contract kernel a) (x : Blocks α) (same grad dx : Bool) :
    let sizes := x.map List.length
    let p := padPlan same grad dx
    let u := trimPlan same grad dx
    kernel u.1 sizes (kernel p.1 sizes x) = x ∧
    (grad && dx = true → kernel p.2 sizes (kernel u.2 sizes x) = x) := by
  rw [(routes same grad dx).1, (routes same grad dx).2]
  cases same <;> cases grad <;> cases dx <;>
    simp [h.identity, h.pad, h.trim, round_trip]

#print axioms size_agreement
#print axioms aligned
#print axioms routes
#print axioms row_counts
#print axioms round_trip
#print axioms forward_backward

end RowLayout
