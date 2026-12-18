-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDeltaPadding
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic

namespace Delta.Padding

def target (d : Nat) := max 64 (2 ^ (d-1).size)

theorem covered (d : Nat) : 64 ≤ target d ∧ d ≤ target d := by
  have := Nat.lt_size_self (d-1)
  unfold target
  omega

theorem power (d : Nat) : ∃ e : Nat, target d = 2 ^ e := by
  by_cases h : 64 ≤ 2 ^ (d-1).size
  · exact ⟨_, max_eq_right h⟩
  · exact ⟨6, max_eq_left (le_of_not_ge h)⟩

theorem minimal (d e : Nat) (low : 64 ≤ 2 ^ e) (h : d ≤ 2 ^ e) :
    target d ≤ 2 ^ e := by
  have i : (d-1).size ≤ e := Nat.size_le.mpr (by omega)
  exact max_le low (Nat.pow_le_pow_right (by decide) i)

theorem extension (k v : Nat) (state : Bool) :
    plan k v state =
      ⟨target k - k, target k - k, target v - v,
       if state then some (target v - v, target k - k) else none⟩ := by
  cases state <;> simp only [plan,target] <;> split_ifs <;> simp <;> omega

theorem restore (r : Dims) (l : Layout) (final : Bool) :
    crop r l final =
      ⟨r.value, if final then some (r.value,r.key) else none,
       (match l with
        | .bshd => [r.batch,r.length]
        | .sbhd => [r.length,r.batch]
        | .thd => [r.tokens]) ++ [r.heads * r.value],
       match l with | .sbhd => true | _ => false⟩ := by
  cases l <;> cases final <;> rfl

abbrev Block := Nat → Nat → ℝ

def restrict (v k : Nat) (x : Block) : Block :=
  fun i j => if i < v ∧ j < k then x i j else 0

def pair (v k : Nat) (x y : Block) :=
  ∑ i ∈ Finset.range v, ∑ j ∈ Finset.range k, x i j * y i j

theorem pad_adjoint {v k w n : Nat} (a : v ≤ w) (b : k ≤ n) (x g : Block) :
    pair w n (restrict v k x) g = pair v k x (restrict v k g) := by
  unfold pair
  rw [← Finset.sum_subset (Finset.range_mono a) (f := fun i =>
    ∑ j ∈ Finset.range n, restrict v k x i j * g i j) (by
      intro i _ h
      simp [restrict, mt Finset.mem_range.mpr h])]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [← Finset.sum_subset (Finset.range_mono b) (f := fun j =>
    restrict v k x i j * g i j) (by
      intro j _ h
      simp [restrict, mt Finset.mem_range.mpr h])]
  exact Finset.sum_congr rfl fun j hj => by
    simp [restrict,Finset.mem_range.mp hi,Finset.mem_range.mp hj]

theorem state_adjoint (r : Dims) (l : Layout) (x g : Block) :
    let extra := ((plan r.key r.value true).state).getD (0,0)
    let cut := ((crop r l true).state).getD (0,0)
    pair (r.value + extra.1) (r.key + extra.2) (restrict r.value r.key x) g =
      pair cut.1 cut.2 x (restrict cut.1 cut.2 g) := by
  simp only [extension,restore,ite_true,Option.getD_some]
  rw [Nat.add_sub_of_le (covered r.value).2, Nat.add_sub_of_le (covered r.key).2]
  exact pad_adjoint (covered _).2 (covered _).2 x g

#print axioms covered
#print axioms power
#print axioms minimal
#print axioms extension
#print axioms restore
#print axioms pad_adjoint
#print axioms state_adjoint
end Delta.Padding
