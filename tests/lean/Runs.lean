-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Operator

namespace Joint
open TELinear LinearState

structure Request (n k : ℕ) where
  rows : ℕ
  a : Batch rows n k

structure Reply (n k : ℕ) where
  rows : ℕ
  o : Output rows n k

variable {n k : ℕ}

inductive Run (t : Tex n k) :
    Runtime n k → List (Request n k) → List (Reply n k) → Runtime n k → Prop where
  | done (s) : Run t s [] [] s
  | call {m : ℕ} {s last xs ys} (a : Batch m n k) (v : Valid a s)
      (next : Run t (execute t a s).2 xs ys last) :
      Run t s (⟨m, a⟩ :: xs) (⟨m, (execute t a s).1⟩ :: ys) last
  | backward_dw {s : Runtime n k} {p last xs ys} (h : pop s.p = some p)
      (next : Run t {s with p := p} xs ys last) : Run t s xs ys last

def referenceRun (s : Snapshot n k) : List (Request n k) → List (Reply n k) × Snapshot n k
  | [] => ([], s)
  | q :: xs =>
    let step := refStep q.a s
    let tail := referenceRun step.2 xs
    (⟨q.rows, step.1⟩ :: tail.1, tail.2)

variable {t : Tex n k} {s last : Runtime n k}
variable {xs : List (Request n k)} {ys : List (Reply n k)}

theorem all_runs (ht : TexContracts t) (run : Run t s xs ys last) :
    referenceRun (observe s) xs = (ys, observe last) := by
  induction run with
  | done => rfl
  | call a v _ ih =>
    simp only [referenceRun, ← linear_correct ht v, ih]
  | @backward_dw s p last xs ys h _ ih =>
    have eq : observe {s with p := p} = observe s := by
      simp only [observe, (pop_correct _ _ h).1]
    rw [eq] at ih
    exact ih

theorem flushed (ht : TexContracts t) (run : Run t s xs ys last)
    (done : last.p.fifo = []) :
    referenceRun (observe s) xs = (ys, ⟨last.p.grads, last.cache, last.marked⟩) := by
  rw [all_runs ht run]
  simp [observe, drain, done]

#print axioms all_runs
#print axioms flushed
end Joint
