-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedShapeOpsAdmission

namespace ShapePublic
open ShapeOps

inductive Target where
  | exactShape (dims : List Nat)
  | inferOne (left right : List Nat)
  | invalid

def Target.scalar : Target → Bool
  | .exactShape ds => ds.isEmpty
  | _ => false

def compatible (n : Nat) : Target → Prop
  | .exactShape ds => ds.prod = n
  | .inferOne xs ys => ∃! k, (xs ++ k :: ys).prod = n
  | .invalid => False

def inferOK (n : Nat) : Target → Bool
  | .exactShape ds => ds.prod == n
  | .inferOne xs ys =>
    let known := xs.prod * ys.prod
    known != 0 && n % known == 0
  | .invalid => false

private theorem unique_length (n d : Nat) :
    (d ≠ 0 ∧ n % d = 0) ↔ ∃! k, d * k = n := by
  constructor
  · rintro ⟨nz, h⟩
    have eq := Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero h)
    exact ⟨n / d, eq, fun _ e => Nat.eq_of_mul_eq_mul_left (Nat.pos_of_ne_zero nz) (e.trans eq.symm)⟩
  · rintro ⟨k, hk, only⟩
    refine ⟨?_, Nat.mod_eq_zero_of_dvd ⟨k, hk.symm⟩⟩
    intro h
    subst d
    simp at hk
    have a := only 0 (by simpa using hk)
    have b := only 1 (by simpa using hk)
    omega

theorem inference (n : Nat) (r : Target) : inferOK n r ↔ compatible n r := by
  cases r with
  | inferOne xs ys =>
    simp only [inferOK, compatible, Bool.and_eq_true, bne_iff_ne, beq_iff_eq,
      unique_length, List.prod_append, List.prod_cons]
    simp only [Nat.mul_left_comm, Nat.mul_comm]
  | _ => simp [inferOK, compatible]

def ModelScope (op : Op) (s : List Nat) (r : Target) : Prop :=
  op = .reshape → compatible s.prod r

def ValidConfig (op : Op) (given : Nat) (s : List Nat) (r : Target) (grad : Bool) : Prop :=
  given = (if op = .add then 1 else 0) ∧ ModelScope op s r ∧
  (op = .reshape → ¬r.scalar ∧ (grad → s ≠ []))

def accepts (op : Op) (given : Nat) (s : List Nat) (r : Target) (grad : Bool) : Bool :=
  !rejected given (required op) &&
    (op != .reshape || (inferOK s.prod r && argsPresent s.isEmpty r.scalar grad))

theorem valid_iff_python (op : Op) (given : Nat) (s : List Nat) (r : Target) (grad : Bool) :
    ValidConfig op given s r grad ↔ accepts op given s r grad := by
  cases op <;> simp [ValidConfig, ModelScope, accepts, inference, required, rejected, argsPresent]
  grind

theorem scalar_failure_iff (s : List Nat) (r : Target) (grad : Bool)
    (native : compatible s.prod r) :
    accepts .reshape 0 s r grad = false ↔ r.scalar ∨ (grad ∧ s = []) := by
  rw [← Bool.not_eq_true, ← valid_iff_python]
  simp [ValidConfig, ModelScope, native]
  grind

theorem backward_failure : accepts .reshape 0 [] (.exactShape [1]) true = false := by rfl
theorem forward_failure : accepts .reshape 0 [1] (.exactShape []) false = false := by rfl

def run {n : Nat} (o : Native n) (c : Config) (a : Inputs n) (op : Op) (given : Nat) :=
  if accepts op given a.x.shape.val (.exactShape a.target.val) c.grad then
    some (extracted o c a op)
  else none

theorem public_step {n : Nat} {o : Native n} {a : Inputs n} {op : Op} (ho : Contracts o)
    (ha : Valid op a) (c : Config) (given : Nat) :
    run o c a op given = some (reference op c a) ↔
      given = (if op = .add then 1 else 0) ∧
      (op = .reshape → a.target.val ≠ [] ∧ (c.grad → a.x.shape.val ≠ [])) := by
  have size := a.target.property.trans a.x.shape.property.symm
  simp [run, step_correct ho ha, ← valid_iff_python, ValidConfig, ModelScope, compatible,
    Target.scalar, size]

#print axioms inference
#print axioms valid_iff_python
#print axioms scalar_failure_iff
#print axioms backward_failure
#print axioms forward_failure
#print axioms public_step

end ShapePublic
