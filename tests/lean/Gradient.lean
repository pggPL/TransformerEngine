-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Runs

namespace Joint
open TELinear LinearState

variable {m n k : ℕ}

def weightGrad (c : Config) (s : Grads (Mat n k) (Vec n)) :=
  if c.w.fuse then s.w.main else s.w.grad.getD 0

def pairing (a : Batch m n k) (o : Output m n k) (s : Grads (Mat n k) (Vec n))
    (u : Mat m k) (v : Mat n k) (z : Vec n) :=
  pair (o.dx.getD 0) u + pair (weightGrad a.cfg s) v + ∑ j, (s.b.getD 0) j * z j

private theorem w_value (a : Batch m n k) :
    weightGrad a.cfg (refStep a (observe initial)).2.grads =
      if a.cfg.w.dw then dW a.g a.x else 0 := by
  cases dw : a.cfg.w.dw <;> cases f : a.cfg.w.fuse <;> cases r : a.cfg.w.reset <;>
    simp [weightGrad, refStep, logicalUpdates, idealWeight, spec, exactOps, observe,
      drain, initial, assignGrad, dw, f, r]

private theorem pairing_correct (a : Batch m n k) (u : Mat m k) (v : Mat n k) (z : Vec n)
    (hx : a.cfg.dx = false → u = 0) (hw : a.cfg.w.dw = false → v = 0)
    (hb : a.cfg.trainB = false → z = 0) :
    pairing a (refStep a (observe initial)).1 (refStep a (observe initial)).2.grads u v z =
      pair a.inputGrad u + pair (dW a.g a.x) v + ∑ j, (if a.cfg.bias then a.dB j else 0) * z j := by
  unfold pairing
  rw [w_value]
  congr 1
  · congr 1
    · cases dx : a.cfg.dx
      · simp [hx dx, pair]
      · simp [refStep, referenceOut, chose, dx]
    · cases dw : a.cfg.w.dw
      · simp [hw dw, pair]
      · rfl
  · cases b : a.cfg.trainB
    · simp [hb b]
    · cases has : a.cfg.bias <;>
        simp [refStep, logicalUpdates, observe, initial, drain, merge, chose, b, has]

theorem stored_derivative {t : Tex n k} (ht : TexContracts t)
    {a : Batch m n k} {o : Output m n k} {last : Runtime n k}
    (run : Run t initial [⟨m, a⟩] [⟨m, o⟩] last) (done : last.p.fifo = [])
    (u : Mat m k) (v : Mat n k) (z : Vec n)
    (hx : a.cfg.dx = false → u = 0) (hw : a.cfg.w.dw = false → v = 0)
    (hb : a.cfg.trainB = false → z = 0) :
    HasDerivAt (fun r : ℝ => loss t (perturb a u v z r))
      (pairing a o last.p.grads u v z) 0 := by
  have eq := flushed ht run done
  simp only [referenceRun, Prod.mk.injEq, List.cons.injEq, Reply.mk.injEq,
    heq_eq_eq, true_and, and_true] at eq
  have ho : (refStep a (observe initial)).1 = o := eq.1
  have hg : (refStep a (observe initial)).2.grads = last.p.grads := by
    exact congrArg Snapshot.grads eq.2
  rw [← ho, ← hg, pairing_correct a u v z hx hw hb]
  exact executed_derivative ht a u v z

#print axioms stored_derivative
end Joint
