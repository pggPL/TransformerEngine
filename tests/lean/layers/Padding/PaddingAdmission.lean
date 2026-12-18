-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedPaddingAdmission

namespace RowLayout

def alignment (custom : Nat) : Recipe → Nat
  | .ordinary => 16
  | .mx => 32
  | .nv => 128
  | .custom => custom

theorem cached (a b given : Nat) (s : Bool) (x y : Recipe) :
    let first := if s then given else alignment a x
    padAlign a b given s x y = (first, first) ∧ trimAlign a b given s x y = (first, first) := by
  cases s <;> cases x <;> cases y <;> exact ⟨rfl, rfl⟩

def ValidConfig (count : Nat) (xs : List Nat) (a given : Nat) (s : Bool) (r : Recipe) :=
  xs.length = count ∧ (if s then 0 < given else 0 < alignment a r)

theorem valid_iff_python (count : Nat) (xs : List Nat) (a b given : Nat) (s : Bool)
    (r next : Recipe) :
    ValidConfig count xs a given s r ↔
      padAccepts count xs ∧ trimAccepts count xs ∧
      0 < (padAlign a b given s r next).2 ∧ 0 < (trimAlign a b given s r next).2 := by
  rw [(cached a b given s r next).1, (cached a b given s r next).2]
  cases s <;> simp [ValidConfig, padAccepts, trimAccepts]

theorem same_iff (xs : List Nat) (a : Nat) (ha : 0 < a) :
    xs = xs.map (padSize a) ↔ ∀ m ∈ xs, a ∣ m := by
  have one (m : Nat) : m = padSize a m ↔ a ∣ m := by
    refine ⟨fun h => h.symm ▸ (aligned a m ha).2.2, ?_⟩
    rintro ⟨k, rfl⟩
    obtain ⟨lower, upper, j, hj⟩ := aligned a (a*k) ha
    rw [hj] at lower upper ⊢
    rw [← Nat.mul_succ] at upper
    have := Nat.le_of_mul_le_mul_left lower ha
    have := Nat.lt_of_mul_lt_mul_left upper
    congr 1
    omega
  induction xs with
  | nil => simp
  | cons m xs ih => simp only [List.map_cons, List.cons.injEq, one, ih, List.forall_mem_cons]

theorem grouped_alignment (a required : Nat) (ha : 0 < a) :
    (∀ m, required ∣ padSize a m) ↔ required ∣ a := by
  constructor
  · intro h
    have h1 : padSize a 1 = a := by
      unfold padSize
      rw [show 1 + a - 1 = a by omega, Nat.div_self ha, Nat.one_mul]
    simpa [h1] using h 1
  · exact fun h m => Nat.dvd_trans h (aligned a m ha).2.2

theorem mx_one_row :
    padSize (alignment 0 .mx) 1 = 32 ∧ ¬128 ∣ padSize (alignment 0 .mx) 1 := by decide

#print axioms cached
#print axioms valid_iff_python
#print axioms same_iff
#print axioms grouped_alignment
#print axioms mx_one_row
end RowLayout
