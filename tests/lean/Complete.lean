-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Gradient
import Rounding

namespace Joint
open TELinear LinearState

variable {n k : ℕ} {t : Tex n k}
variable {xs : List (Request n k)} {ys : List (Reply n k)} {last : Runtime n k}

def finish (s : Runtime n k) : Runtime n k := {s with p := ⟨drain s.p, []⟩}

theorem can_finish (s : Runtime n k) (run : Run t (finish s) xs ys last) :
    Run t s xs ys last := by
  rcases s with ⟨⟨g, jobs⟩, cache, mark⟩
  induction jobs generalizing g with
  | nil => exact run
  | cons j rest ih =>
    apply Run.backward_dw (p := ⟨commit g j, rest⟩) rfl
    exact ih (commit g j) run

theorem exists_run (t : Tex n k) (w : Mat n k) (xs : List (Request n k))
    (ok : ∀ q ∈ xs, q.a.cfg.w.dist = false ∧ q.a.w = w)
    (s : Runtime n k) (cached : s.cache = none ∨ s.cache = some w) :
    ∃ ys last, Run t s xs ys last ∧ last.p.fifo = [] := by
  induction xs generalizing s with
  | nil => exact ⟨[], finish s, can_finish s (.done _), rfl⟩
  | cons q qs ih =>
    obtain ⟨safe, eq⟩ := ok q (by simp)
    have fresh : Fresh q.a (finish s).cache := by
      change Fresh q.a s.cache
      rcases cached with h | h
      · rw [h]
        exact cold q.a
      · exact fun _ => h.trans (congrArg some eq.symm)
    have v : Valid q.a (finish s) := ⟨safe, by intro _ _; rfl, fresh⟩
    let next := (execute t q.a (finish s)).2
    have hc : next.cache = none ∨ next.cache = some w := by
      change publish q.a (finish s).cache = none ∨ publish q.a (finish s).cache = some w
      rw [(cache_correct fresh).2]
      unfold referenceCache
      split
      · exact Or.inr (congrArg some eq)
      · exact cached
    obtain ⟨ys, last, run, done⟩ :=
      ih (fun p h => ok p (List.mem_cons_of_mem q h)) next hc
    exact ⟨_, last, can_finish s (.call q.a v run), done⟩

#print axioms can_finish
#print axioms exists_run


theorem general_linear (ht : TexContracts t) (w : Mat n k) (xs : List (Request n k))
    (localW : ∀ q ∈ xs, q.a.cfg.w.dist = false) (same : ∀ q ∈ xs, q.a.w = w) :
    let expected := referenceRun (observe initial) xs
    ∃ last, Run t initial xs expected.1 last ∧ last.p.fifo = [] ∧
      (⟨last.p.grads, last.cache, last.marked⟩ : Snapshot n k) = expected.2 := by
  obtain ⟨ys, last, run, done⟩ := exists_run t w xs (fun q h => ⟨localW q h, same q h⟩) initial (Or.inl rfl)
  simp only [flushed ht run done]
  exact ⟨last, run, done, rfl⟩

theorem general_minibatch (ht : TexContracts t) (w : Mat n k) (q : Request n k)
    (xs : List (Request n k)) (localW : ∀ p ∈ q :: xs, p.a.cfg.w.dist = false)
    (same : ∀ p ∈ q :: xs, p.a.w = w) (reset : q.fused true) (adds : ∀ p ∈ xs, p.fused false) :
    let expected := referenceRun (observe initial) (q :: xs)
    ∃ last, Run t initial (q :: xs) expected.1 last ∧ last.p.fifo = [] ∧
      last.p.grads.w.main = ((q :: xs).map Request.delta).sum ∧ last.p.grads.w.grad = none ∧
      ∀ v, HasDerivAt (totalLoss t v (q :: xs)) (pair last.p.grads.w.main v) 0 := by
  obtain ⟨last, run, done, _⟩ := general_linear ht w (q :: xs) localW same
  obtain ⟨total, untouched⟩ := main_grad_sum ht run done reset adds
  exact ⟨last, run, done, total, untouched, main_grad_derivative ht run done reset adds⟩

#print axioms general_linear
#print axioms general_minibatch
end Joint
