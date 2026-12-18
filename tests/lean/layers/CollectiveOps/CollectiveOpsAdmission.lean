-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedCollectiveOpsAdmission

namespace CollectiveOps

def ValidConfig (op : Kind) (back : Bool) (p : Nat) (shape : List Nat) : Prop :=
  p = 1 ∨ match action op back with
    | .gather => shape ≠ []
    | .scatter => ∃ rows tail, shape = rows :: tail ∧ p ∣ rows
    | _ => True

theorem admission_iff (op : Kind) (back : Bool) (p : Nat) (shape : List Nat) :
    status op back p shape = .ok ↔ ValidConfig op back p shape := by
  cases shape with
  | nil =>
    cases op <;> cases back <;> by_cases hp : p = 1 <;> simp [status, ValidConfig, action, hp]
  | cons n rest =>
    cases op <;> cases back <;> by_cases hp : p = 1 <;> by_cases hn : n % p = 0 <;>
      simp [status, ValidConfig, action, hp, hn, Nat.dvd_iff_mod_eq_zero]

theorem backward_accepts (op : Kind) (p n : Nat) (tail : List Nat) (hp : 0 < p)
    (accepted : status op false p (n :: tail) = .ok) :
    status op true p (width op false n p :: tail) = .ok ∧
    width op true (width op false n p) p = n := by
  rw [admission_iff] at accepted ⊢
  constructor
  · cases op <;> simp [ValidConfig, action, width]
  · apply gradient_rows op n p hp
    intro h
    subst op
    simp [ValidConfig, action] at accepted
    rcases accepted with rfl | aligned
    · exact one_dvd _
    · exact aligned

theorem scalar_gather (p : Nat) (h : p ≠ 1) :
    status .AllGather false p [] = .index ∧ status .ReduceScatter true p [] = .index := by
  simp [status, h]

#print axioms admission_iff
#print axioms backward_accepts
#print axioms scalar_gather
end CollectiveOps
