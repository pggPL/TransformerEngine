-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoEWindow

namespace MoE.Window

theorem allocation (x h : Nat) :
    data x h = rounded (x*h) 256 ∧ allocated x h = data x h + scales x h := by
  simp [data, allocated, scales, rounded]

theorem bounds (x h d s : Nat) : rejects x h d s = false ↔ Fits x h d s := by
  simp [rejects, Fits, scales, rounded, Bool.or_eq_false_iff]

theorem capacity (x m h : Nat) (le : x ≤ m) :
    rejects x h (data m h) (allocated m h - data m h) = false := by
  rw [bounds, (allocation m h).2, Nat.add_sub_cancel_left, (allocation m h).1]
  constructor
  · have := Nat.mul_le_mul_right h le
    unfold rounded
    omega
  · apply Nat.mul_le_mul_right
    unfold rounded
    omega

theorem capacity_iff (x m h : Nat) (positive : 0 < h) (aligned : h % 512 = 0) :
    rejects x h (data m h) (allocated m h - data m h) = false ↔ x ≤ m := by
  refine ⟨fun ok => ?_, capacity x m h⟩
  have fit := ((bounds _ _ _ _).mp ok).1
  have exactData : data m h = m*h := by
    rw [(allocation m h).1]
    obtain ⟨k,rfl⟩ := Nat.dvd_of_mod_eq_zero aligned
    rw [Nat.mul_left_comm m 512 k]
    unfold rounded
    omega
  rw [exactData] at fit
  exact Nat.le_of_mul_le_mul_right fit positive

theorem capture (present supported capturing : Bool) :
    action present supported capturing = .reject ↔ ¬ present ∧ supported ∧ capturing := by
  cases present <;> cases supported <;> cases capturing <;> simp [action]

theorem reuse (old : Option Key) (key : Key) :
    refresh old key = false ↔ old = some key := by
  cases old <;> simp [refresh]

theorem teardown (failure : Bool) :
    retained failure = false ∧ action (retained failure) true true = .reject := by
  cases failure <;> exact ⟨rfl,rfl⟩

#print axioms allocation
#print axioms bounds
#print axioms capacity_iff
#print axioms capacity
#print axioms capture
#print axioms reuse
#print axioms teardown

end MoE.Window
