-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Runs

namespace Joint
open TELinear LinearState

variable {n k : ℕ}

def Request.delta (q : Request n k) : Mat n k := dW q.a.g q.a.x

def Request.fused (q : Request n k) (reset : Bool) : Prop :=
  q.a.cfg.w.dw = true ∧ q.a.cfg.w.fuse = true ∧ q.a.cfg.w.reset = reset

theorem fused_tail (s : Snapshot n k) (xs : List (Request n k)) (adds : ∀ q ∈ xs, q.fused false) :
    (referenceRun s xs).2.grads.w =
      {s.grads.w with main := s.grads.w.main + (xs.map Request.delta).sum} := by
  induction xs generalizing s with
  | nil => simp [referenceRun]
  | cons q xs ih =>
    obtain ⟨dw, f, r⟩ := adds q (by simp)
    have rest := ih (refStep q.a s).2 (fun p h => adds p (List.mem_cons_of_mem q h))
    simp only [referenceRun, rest]
    simp [refStep, logicalUpdates, idealWeight, spec, exactOps, Request.delta, dw, f, r, add_assoc]

variable {t : Tex n k} {s last : Runtime n k}
variable {q : Request n k} {xs : List (Request n k)} {ys : List (Reply n k)}

theorem main_grad_sum (ht : TexContracts t) (run : Run t s (q :: xs) ys last)
    (done : last.p.fifo = []) (reset : q.fused true) (adds : ∀ p ∈ xs, p.fused false) :
    last.p.grads.w.main = ((q :: xs).map Request.delta).sum ∧
    last.p.grads.w.grad = (observe s).grads.w.grad := by
  obtain ⟨dw, f, r⟩ := reset
  have hw := congrArg (fun z => z.2.grads.w) (flushed ht run done)
  simp only [referenceRun, fused_tail _ xs adds] at hw
  simp [refStep, logicalUpdates, idealWeight, spec, dw, f, r] at hw
  rw [← hw]
  simp [Request.delta]

def totalLoss (t : Tex n k) (v : Mat n k) :
    List (Request n k) → ℝ → ℝ
  | [], _ => 0
  | p :: ps, r => loss t (perturb p.a 0 v 0 r) + totalLoss t v ps r

private theorem w_deriv (ht : TexContracts t) (q : Request n k) (v : Mat n k) :
    HasDerivAt (fun r => loss t (perturb q.a 0 v 0 r)) (pair q.delta v) 0 := by
  simpa [Request.delta, pair] using executed_derivative ht q.a 0 v 0

private theorem sum_deriv (ht : TexContracts t)
    (xs : List (Request n k)) (v : Mat n k) :
    HasDerivAt (totalLoss t v xs) (pair (xs.map Request.delta).sum v) 0 := by
  induction xs with
  | nil =>
    simp [pair]
    exact hasDerivAt_const _ _
  | cons q xs ih =>
    have step := (w_deriv ht q v).fun_add ih
    simp only [List.map_cons, List.sum_cons]
    have plus (a b : Mat n k) : pair (a + b) v = pair a v + pair b v := by
      simp [pair, add_mul, Finset.sum_add_distrib]
    rw [plus]
    exact step

theorem main_grad_derivative (ht : TexContracts t) (run : Run t s (q :: xs) ys last)
    (done : last.p.fifo = []) (reset : q.fused true) (adds : ∀ p ∈ xs, p.fused false)
    (v : Mat n k) :
    HasDerivAt (totalLoss t v (q :: xs)) (pair last.p.grads.w.main v) 0 := by
  rw [(main_grad_sum ht run done reset adds).1]
  exact sum_deriv ht _ _

#print axioms main_grad_sum
#print axioms main_grad_derivative
end Joint
