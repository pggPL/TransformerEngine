-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDeltaSummary

namespace Delta.Summary

variable {v k : Nat}

def applyMap (s : State v k) (p : MapPair v k) := s * p.2 + p.1

structure Local (v k : Nat) where
  ops : Ops v k
  h : State v k
  t : State k k
  r : State v k
  front : Support
  fallback : Support
  back : Support
  delta : State v k
  loss : ℝ

structure Contract (p : Local v k) : Prop where
  direct : p.front = .native → p.ops.direct = (p.h,p.t)
  zero : p.back ≠ .native → p.fallback = .native → p.ops.zero.2 = p.t
  reverse : p.back = .native → p.ops.reverse = (p.r,p.t.transpose)
  finish : p.front ≠ .native → ∀ s, p.ops.finish s = s * p.t + p.h
  basis : p.front ≠ .native ∨ (p.back ≠ .native ∧ p.fallback ≠ .native) →
    ∀ x, p.ops.basis x = x * p.t
  vjp : p.back ≠ .native → ∀ x, p.ops.vjp x = p.r

variable {p : Local v k}

theorem forward_correct (ok : Contract p) :
    forward p.ops p.front = (p.h,p.t) := by
  by_cases native : p.front = .native
  · rw [native,forward,ok.direct native]
  · have a := ok.finish native 0
    have b := ok.basis (.inl native) 1
    cases h : p.front <;> simp [h,forward,a,b] at native ⊢

theorem backward_correct (ok : Contract p) :
    backward p.ops p.fallback p.back = (p.r,p.t.transpose) := by
  by_cases native : p.back = .native
  · cases p.fallback <;> simp [native,backward,ok.reverse native]
  have grad := ok.vjp native 0
  by_cases direct : p.fallback = .native
  · cases h : p.back <;> simp [h,direct,backward,grad,ok.zero native direct] at native ⊢
  · have b := ok.basis (.inr ⟨native,direct⟩) 1
    cases h : p.back <;> cases f : p.fallback <;>
      simp [h,f,backward,grad,b] at native direct ⊢

def prefixState (s : State v k) (p : Local v k) :=
  applyMap s (forward p.ops p.front)

theorem compose (ps : List (Local v k)) (valid : ∀ q ∈ ps, Contract q) (s : State v k) :
    ps.foldl prefixState s = ps.foldl (fun x q => x * q.t + q.h) s := by
  induction ps generalizing s with
  | nil => rfl
  | cons q qs ih =>
    rw [List.foldl_cons, List.foldl_cons, ih (fun a h => valid a (List.mem_cons_of_mem _ h))]
    simp [prefixState,applyMap,forward_correct (valid q (by simp))]

def pair (x y : State v k) := ∑ i, ∑ j, x i j * y i j

theorem transpose_adjoint (d g : State v k) (t : State k k) :
    pair (d * t) g = pair d (g * t.transpose) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Matrix.mul_apply,Matrix.transpose_apply,Finset.sum_mul,Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

def fragment (p : Local v k) : Context.Fragment (State v k) where
  tangentState d := d * (forward p.ops p.front).2 + p.delta
  outputPair d := pair d p.r + p.loss
  inputPair g := pair p.delta g + p.loss
  backwardSummary g := applyMap g (backward p.ops p.fallback p.back)

theorem dual (ok : Contract p) : Context.Dual pair (fragment p) := by
  intro d g
  have addL (a b c : State v k) : pair (a+b) c = pair a c + pair b c := by
    simp [pair,add_mul,Finset.sum_add_distrib]
  have addR (a b c : State v k) : pair a (b+c) = pair a b + pair a c := by
    simp [pair,mul_add,Finset.sum_add_distrib]
  simp only [fragment,forward_correct ok,backward_correct ok,applyMap,addL,addR,transpose_adjoint]
  ring

theorem distributed (ps : List (Local v k)) (valid : ∀ q ∈ ps, Contract q) (d g : State v k) :
    let fs := ps.map fragment
    pair (fs.foldl (fun x f => f.tangentState x) d) g + Context.losses d fs =
      pair d (Context.suffixGrad g fs) + Context.delivered g fs := by
  apply Context.distributed_adjoint
  intro f h
  obtain ⟨q,hq,rfl⟩ := List.mem_map.mp h
  exact dual (valid q hq)

#print axioms forward_correct
#print axioms backward_correct
#print axioms compose
#print axioms transpose_adjoint
#print axioms dual
#print axioms distributed
end Delta.Summary
