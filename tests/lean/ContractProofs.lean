-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Contracts
import Std.Do

namespace Joint.Contracts
open Std.Do LinearState

set_option mvcgen.warning false

variable {m n k : ℕ}

def linear (t : Tex n k) (a : Batch m n k) : StateT (Runtime n k) Option (Output m n k) :=
  modifyGet (execute t a)

def backwardDW (trainable : Bool) : StateT (Runtime n k) Option Bool := do
  let s ← get
  let action := DW.mk trainable (!s.p.fifo.isEmpty)
  if action.failed then failure
  if action.popped then
    let some p := pop s.p | failure
    set {s with p := p}
  return action.hooked

def step (t : Tex n k) (a : Batch m n k) :
    StateT (Runtime n k) Option (Output m n k × Bool) := do
  let out ← linear t a
  let hooked ← if a.cfg.w.delay then backwardDW a.cfg.w.dw else pure false
  return (out, hooked)

@[spec] theorem linear_spec (t : Tex n k) (a : Batch m n k) (old : Runtime n k) :
    ⦃fun s => ⌜s = old ∧ Linear.requires t a old⌝⦄
      linear t a
    ⦃⇓ out s => ⌜Linear.ensures a old out s⌝⦄ := by
  mvcgen [linear]
  rename_i s h result
  obtain ⟨rfl, ht, valid⟩ := h
  refine ⟨linear_correct ht valid, ?_, ?_⟩
  · simp only [result, execute, actualUpdates, schedule, submit, deferred]
    split <;> simp_all
  · simp only [deferred, Bool.and_eq_true]
    rintro ⟨w, d⟩
    exact (no_early_write _ _ _ _ _ w d).1

@[spec] theorem backwardDW_spec (trainable : Bool) (old : Runtime n k) :
    ⦃fun s => ⌜s = old ∧ BackwardDW.requires trainable old⌝⦄
      backwardDW trainable
    ⦃⇓ hooked s => ⌜BackwardDW.ensures old hooked s⌝⦄ := by
  rcases old with ⟨⟨g, _ | ⟨j, rest⟩⟩, cache, marked⟩ <;> cases trainable <;>
    mvcgen [backwardDW] <;>
    simp_all +zetaDelta [BackwardDW.requires, BackwardDW.ensures, DW.popped, DW.failed,
      DW.hooked, pop, observe, drain] <;> grind

theorem empty_trainable (s : Runtime n k) (empty : s.p.fifo = []) :
    (backwardDW true).run s = none := by
  rcases s with ⟨⟨g, jobs⟩, cache, marked⟩
  change jobs = [] at empty
  subst jobs
  rfl

private theorem finish {a : Batch m n k} {out : Output m n k} {old s : Runtime n k}
    {hooked : Bool} (hook : hooked = a.cfg.w.delay)
    (empty : s.p.fifo.length = 0) (eq : (out, observe s) = refStep a (observe old)) :
    Step.ensures a old out hooked s := by
  have done := List.length_eq_zero_iff.mp empty
  exact ⟨hook, done, by simpa [observe, drain, done] using eq⟩

@[spec] theorem step_spec (t : Tex n k) (a : Batch m n k) (old : Runtime n k) :
    ⦃fun s => ⌜s = old ∧ Step.requires t a old⌝⦄
      step t a
    ⦃⇓ result s => ⌜Step.ensures a old result.1 result.2 s⌝⦄ := by
  mvcgen [step]
  all_goals try apply finish
  all_goals grind [Step.requires, Linear.ensures, BackwardDW.requires, BackwardDW.ensures,
    deferred, Bool.toNat, List.length_drop]

#print axioms linear_spec
#print axioms backwardDW_spec
#print axioms empty_trainable
#print axioms step_spec
end Joint.Contracts
