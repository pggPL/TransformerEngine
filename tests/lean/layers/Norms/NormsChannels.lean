-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormsChannels
import Mathlib.Algebra.BigOperators.Group.List.Basic

namespace FuserChannels
variable {T S : Type} [AddMonoid T] [AddMonoid S]

abbrev Contribution (A : Type) := Bool × Option A

def step (prior : Option T) (x : Contribution T) := collect x.1 prior x.2

def visible (x : Contribution T) := if x.1 then x.2 else none

def routed (caller : Option T) (xs : List (Contribution T)) :=
  publish (!xs.isEmpty) caller (xs.foldl step none)

private theorem missing (seed : Option T) (xs : List (Contribution T)) :
    xs.foldl step seed = none ↔ seed = none ∧ ∀ x ∈ xs, visible x = none := by
  induction xs generalizing seed with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, ih]
    rcases x with ⟨_ | _, _ | g⟩ <;> cases seed <;> simp [visible, step, collect]

theorem missing_iff (caller : Option T) (xs : List (Contribution T)) :
    routed caller xs = none ↔ caller = none ∧ ∀ x ∈ xs, visible x = none := by
  have hp (a b : Option T) : publish true a b = none ↔ a = none ∧ b = none := by
    cases a <;> cases b <;> simp [publish]
  cases xs with
  | nil => cases caller <;> simp [routed, publish]
  | cons x xs =>
    change publish true caller ((x :: xs).foldl step none) = none ↔ _
    rw [hp, missing]
    simp

private theorem contributions (seed : Option T) (xs : List (Contribution T)) :
    (xs.foldl step seed).getD 0 = seed.getD 0 + (xs.map fun x => (visible x).getD 0).sum := by
  induction xs generalizing seed with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, ih]
    rcases x with ⟨_ | _, _ | g⟩ <;> cases seed <;> simp [step,collect,visible,add_assoc]

theorem fanout (caller : Option T) (xs : List (Contribution T)) :
    (routed caller xs).getD 0 =
      caller.getD 0 + (xs.map fun x => (visible x).getD 0).sum := by
  have hp (a b : Option T) : (publish true a b).getD 0 = a.getD 0 + b.getD 0 := by
    cases a <;> cases b <;> simp [publish]
  cases xs with
  | nil => cases caller <;> simp [routed, publish]
  | cons x xs =>
    change (publish true caller ((x :: xs).foldl step none)).getD 0 = _
    rw [hp, contributions]
    simp

theorem pairing (f : T →+ S) (caller : Option T) (xs : List (Contribution T)) :
    f ((routed caller xs).getD 0) =
      f (caller.getD 0) + (xs.map fun x => f ((visible x).getD 0)).sum := by
  simp [fanout, map_list_sum, Function.comp_def]

#print axioms missing_iff
#print axioms fanout
#print axioms pairing
end FuserChannels
