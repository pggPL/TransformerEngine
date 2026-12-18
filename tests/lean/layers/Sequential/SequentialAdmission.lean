-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSequentialAdmission
import SequentialCorrectness

namespace TESequential

theorem stale_iff (e : Edit) (warm : Bool) :
    (mutation e warm).2.1 ≠ (mutation e warm).1 ↔ warm ∧ (e = .attr ∨ e = .delete) := by
  cases e <;> cases warm <;> decide

theorem invalidation (e : Edit) (warm : Bool) :
    (mutation e warm).2.2 ↔ ¬warm ∨ (e ≠ .attr ∧ e ≠ .delete) := by
  cases e <;> cases warm <;> decide

def runChildren (f : Nat → T → T) (x : T) (ids : List Nat) := ids.foldl (fun x i => f i x) x

theorem replacement (f : Nat → T → T) (x : T) :
    runChildren f x (mutation .attr true).2.1 = runChildren f x (mutation .attr true).1 ↔
      f 1 x = f 2 x := Iff.rfl

theorem wrong_output :
    let f := fun (i : Nat) (x : Int) => if i = 1 then x else max 0 x
    runChildren f (-1) (mutation .attr true).2.1 ≠ runChildren f (-1) (mutation .attr true).1 := by
  decide

theorem wrong_gradient :
    let f := fun (i : Nat) (x : Int × Int) => if i = 1 || x.1 > 0 then x else (0,0)
    (runChildren f (-1,1) (mutation .attr true).2.1).2 = 1 ∧
      (runChildren f (-1,1) (mutation .attr true).1).2 = 0 := by
  decide

def requested : Key → Option (Nat × Nat)
  | .absent => some (0,0)
  | .objectKey => some (7,0)
  | .index | .negative | .repeat => some (0,7)
  | .override => some (8,0)
  | _ => none

theorem keyword_iff (k : Key) : keywords k = requested k ↔ k ≠ .repeat := by
  cases k <;> decide

theorem keyword_alias : keywords .repeat = some (7,0) := by rfl

variable {A B T : Type}

def accepted (p : Children A B T) : List (Group A B) → Nat → Bool
  | [], _ => true
  | g :: gs, n =>
    let k := ports p g
    !rejected (min n k) k && accepted p gs (n - k)

theorem enough_iff (p : Children A B T) (gs : List (Group A B)) (n : Nat) :
    accepted p gs n ↔ required p gs ≤ n := by
  induction gs generalizing n with
  | nil => simp [accepted,required]
  | cons g gs ih =>
    simp [accepted, rejected, ih, required]
    omega

private theorem need_group {p : Children A B T} {m : Model A B T} (h : Contracts p m)
    (gs : List (Group A B)) (nonempty : ∀ os, Sum.inl os ∈ gs → os ≠ []) :
    required p gs = need m (gs.flatMap expand) := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    have tail := ih (fun os mem => nonempty os (.tail _ mem))
    have head : ports p g = need m (expand g) := by
      cases g with
      | inl os => exact h.arity _ (nonempty os (.head _))
      | inr b => rfl
    simp only [required, need] at head tail ⊢
    rw [List.map_cons, List.sum_cons, List.flatMap_cons, List.map_append,
        List.sum_append, head, tail]

private theorem nonempty_groups (gs : List (Group A B)) (h : packed gs) :
    ∀ os, Sum.inl os ∈ gs → os ≠ [] := by
  induction gs with
  | nil => simp
  | cons g gs ih =>
    cases g with
    | inr => simpa using ih h
    | inl os =>
      intro xs mem
      simp only [List.mem_cons, Sum.inl.injEq] at mem
      rcases mem with rfl | mem
      · exact h.1
      · exact ih h.2.2 xs mem

variable {p : Children A B T} {m : Model A B T}

theorem total_arity (h : Contracts p m) (ops : List (Op A B)) :
    required p (pyGroups ops) = need m ops := by
  have ne := nonempty_groups _ (maximal_groups ops)
  rw [need_group h _ (fun os mem => ne os (List.mem_reverse.mpr mem)), order_preserved]

def ValidConfig (m : Model A B T) (ops : List (Op A B)) (s : State T) :=
  need m ops ≤ s.inputs.length

def invoke (p : Children A B T) (ops : List (Op A B)) (s : State T) :=
  if accepted p (pyGroups ops) s.inputs.length then some (pyForward p ops s) else none

theorem valid_iff_python (h : Contracts p m) (ops : List (Op A B)) (s : State T) :
    ValidConfig m ops s ↔ invoke p ops s = some (eval m ops s) := by
  simp only [ValidConfig, invoke, enough_iff, total_arity h]
  split <;> simp_all [sequential_correct h]

#print axioms stale_iff
#print axioms invalidation
#print axioms replacement
#print axioms wrong_output
#print axioms wrong_gradient
#print axioms keyword_iff
#print axioms keyword_alias
#print axioms total_arity
#print axioms valid_iff_python

end TESequential
