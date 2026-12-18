-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDeltaContext
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring

namespace Delta.Context

theorem dispatch_iff (ranks : ℕ) (group ck : Bool) :
    dispatch ranks group ck = ⟨group && decide (1 < ranks), group || ck, ck⟩ := by
  cases group <;> cases ck <;> simp [dispatch] <;> grind

theorem descriptor_order (sequence first last rank slots i : ℤ) (dense reverse : Bool) :
    let d := describe sequence first last rank slots dense reverse
    d.sequence = sequence ∧ d.count = (if reverse then last - rank else rank - first) ∧
    d.start + i * d.stride =
      (if reverse then last - i else first + i) * slots + if dense then sequence else 0 := by
  cases dense <;> cases reverse <;> simp [describe] <;> ring

def live : Role → Bool
  | .first | .middle | .last | .only => true
  | _ => false

def exchange : Role → Bool
  | .first | .middle | .last | .waiting => true
  | _ => false

def ownsInput : Role → Bool
  | .first | .only => true
  | _ => false

def ownsOutput : Role → Bool
  | .last | .only => true
  | _ => false

def expected (r : Role) (initial final : Bool) : Routing :=
  let allGather := if exchange r then [Event.gather] else []
  let allReduce := if final then [Event.reduce] else []
  let front := if live r && !ownsOutput r then [Event.forwardSummary] else []
  let back := if live r && !ownsInput r then [Event.backwardSummary] else []
  let send := if ownsOutput r then Source.state else match r with
    | .empty => if initial then .initial else .zero
    | _ => .zero
  let receive := if ownsInput r then Source.localGrad else match r with
    | .empty => if final then .reduced else .zero
    | _ => .zero
  { events := front ++ allGather ++ [.prefix (live r && initial)] ++
      (if live r then [.localCall] else []) ++ allReduce ++ [.save] ++ allReduce ++
      back ++ allGather ++ [.prefix (live r && final)] ++ (if live r then [.pullback] else [])
    terminal := if final then send else .absent
    initialGradient := if initial then receive else .absent }

theorem protocol (r : Role) (initial final : Bool) :
    route r initial final = expected r initial final := by
  cases r <;> cases initial <;> cases final <;> rfl

variable {ι : Type} [Fintype ι] {S : Type} [AddCommMonoid S]

def eval (init state localGrad reduced : S) : Source → S
  | .absent | .zero => 0
  | .initial => init
  | .state => state
  | .localGrad => localGrad
  | .reduced => reduced

theorem replicate (role : ι → Role) (last : ι)
    (nonempty : ∀ i, role i ≠ .empty)
    (onlyLast : ∀ i, ownsOutput (role i) ↔ i = last)
    (init : S) (states : ι → S) (initial : Bool) :
    ∑ i, eval init (states i) 0 0 (route (role i) initial true).terminal = states last := by
  classical
  calc
    _ = ∑ i, if i = last then states i else 0 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [protocol, ← onlyLast]
      have h := nonempty i
      cases hr : role i <;> simp [hr, expected, ownsOutput, eval] at h ⊢
    _ = _ := by simp

theorem chain_state (role : ι → Role) (first : ι)
    (nonempty : ∀ i, role i ≠ .empty)
    (onlyFirst : ∀ i, ownsInput (role i) ↔ i = first)
    (localGrad replica : ι → S) (final : Bool) :
    ∑ i, eval 0 0 (localGrad i) (∑ j, replica j)
      (route (role i) true final).initialGradient = localGrad first := by
  classical
  calc
    _ = ∑ i, if i = first then localGrad i else 0 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [protocol, ← onlyFirst]
      have h := nonempty i
      cases hr : role i <;> simp [hr, expected, ownsInput, eval] at h ⊢
    _ = _ := by simp

theorem empty_sequence (role : ι → Role) (owner : ι)
    (ownership : ∀ i, role i = .empty ↔ i = owner)
    (idle : ∀ i, live (role i) = false) (seed : S) (replica : ι → S) :
    (∑ i, eval seed 0 0 0 (route (role i) true true).terminal) = seed ∧
    (∑ i, eval 0 0 0 (∑ j, replica j) (route (role i) true true).initialGradient) =
      ∑ j, replica j := by
  classical
  have h (i : ι) :
      eval seed 0 0 0 (route (role i) true true).terminal =
        (if i = owner then seed else 0) ∧
      eval 0 0 0 (∑ j, replica j) (route (role i) true true).initialGradient =
        (if i = owner then ∑ j, replica j else 0) := by
    have inactive := idle i
    rw [← ownership]
    cases role i <;> simp_all [live, route, eval]
  simp [fun i => (h i).1, fun i => (h i).2]

structure Fragment (X : Type) where
  tangentState : X → X
  outputPair : X → ℝ
  inputPair : X → ℝ
  backwardSummary : X → X

variable {X : Type}

def Dual (pair : X → X → ℝ) (f : Fragment X) : Prop :=
  ∀ d g, pair (f.tangentState d) g + f.outputPair d =
    pair d (f.backwardSummary g) + f.inputPair g

def losses (d : X) : List (Fragment X) → ℝ
  | [] => 0
  | f :: fs => f.outputPair d + losses (f.tangentState d) fs

def suffixGrad (g : X) (fs : List (Fragment X)) :=
  fs.foldr (fun f a => f.backwardSummary a) g

def delivered (g : X) : List (Fragment X) → ℝ
  | [] => 0
  | f :: fs => f.inputPair (suffixGrad g fs) + delivered g fs

theorem distributed_adjoint (pair : X → X → ℝ) (fs : List (Fragment X))
    (ok : ∀ f ∈ fs, Dual pair f) (d g : X) :
    pair (fs.foldl (fun x f => f.tangentState x) d) g + losses d fs =
      pair d (suffixGrad g fs) + delivered g fs := by
  induction fs generalizing d with
  | nil => rfl
  | cons f fs ih =>
    have tail := ih (fun a h => ok a (List.mem_cons_of_mem _ h)) (f.tangentState d)
    have head := ok f (by simp) d (suffixGrad g fs)
    rw [List.foldl_cons, losses, delivered]
    change _ = pair d (f.backwardSummary (suffixGrad g fs)) + _
    rw [← add_assoc, add_right_comm, tail, add_right_comm, head, add_assoc]

#print axioms dispatch_iff
#print axioms descriptor_order
#print axioms protocol
#print axioms replicate
#print axioms chain_state
#print axioms empty_sequence
#print axioms distributed_adjoint
end Delta.Context
