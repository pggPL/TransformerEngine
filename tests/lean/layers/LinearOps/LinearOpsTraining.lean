-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LinearOpsParallel
import ExtractedLinearOpsTraining

namespace JointOps
open LinearOpsDist TELinear Joint ParallelLinear

def supported (c : Call) :=
  c.route = .basic ∨ (c.mode ≠ .row ∧ c.mode ≠ .rowSP)

def active (c : Call) := c.dx ∨ c.dw ∨ (c.db ∧ c.route = .biased)

set_option maxHeartbeats 1100000 in
theorem dispatch (c : Call) :
    (customF c ↔ c.jit ∧ supported c ∧ c.buffer = .off) ∧
    (customB c ↔ c.jit ∧ supported c ∧ active c ∧
      (c.buffer = .off ∨ (¬c.dx ∧ ¬c.dw))) := by
  cases r : c.route <;> cases h : c.mode <;>
    simp [customF, customB, h, r, supported, active] <;> grind

theorem split_passes :
    let c : Call := ⟨true, false, false, .add, true, .biased, .column, .high⟩
    customF c = false ∧ customB c = true := ⟨rfl, rfl⟩

theorem delivery (c : Call) :
    (rejected c ↔ c.dw ∧ c.buffer = .missing) ∧
    (hasDX c ↔ ¬rejected c ∧ (c.dx ∨ c.dw)) ∧
    (hasDW c ↔ c.dw ∧ (c.buffer = .off ∨ c.buffer = .replace)) ∧
    (hasDB c ↔ ¬rejected c ∧ active c ∧ c.route = .biased) ∧
    (aliasMain c ↔ c.dw ∧ c.buffer = .replace) ∧
    (marked c ↔ c.dw ∧ c.buffer = .add) ∧
    write c = (if c.dw then match c.buffer with
      | .add => .add
      | .replace => .replace
      | _ => .untouched
      else .untouched) := by
  cases r : c.route <;> cases b : c.buffer <;>
    simp [b, r, rejected, hasDX, hasDW, hasDB, aliasMain, marked, write, active] <;> grind

variable {l m n k : ℕ}

structure Step (d : Mode) (l m n k : ℕ) where
  y : Mat (yRows d l m) n
  dx : Option (Mat (xRows d l m) k)
  dw : Option (Mat n k)
  db : Option (Vec n)
  main : Mat n k
  marked : Bool
  aliasMain : Bool

def observed (t : Tex n k) (net : Network l m n k) (q : Quant n k) (c : Call)
    (a : Data c.mode l m n k) : Option (Step c.mode l m n k) :=
  if rejected c then none else
    let r := LinearOpsDist.extracted t net q c.mode c.route c.precision a
    let next := match write c with
      | .untouched => a.old
      | .replace => r.dw
      | .add => a.old + r.dw
    some ⟨r.y, if hasDX c then some r.dx else none, if hasDW c then some r.dw else none,
      if hasDB c then r.bias else none, next, marked c, aliasMain c⟩

def target (net : Network l m n k) (q : Quant n k) (c : Call)
    (a : Data c.mode l m n k) : Step c.mode l m n k :=
  let r := LinearOpsDist.reference net q c.mode c.route c.precision a
  let fused := c.dw && decide (c.buffer ≠ .off)
  ⟨r.y, if c.dx || c.dw then some r.dx else none,
   if c.dw && !fused then some r.dw else none,
   if c.dx || c.dw || c.db then r.bias else none,
   if fused then (if c.buffer = .replace then r.dw else a.old + r.dw) else a.old, fused, false⟩

theorem training_iff {t : Tex n k} (ht : TexContracts t) (net : Network l m n k)
    (q : Quant n k) (c : Call) (a : Data c.mode l m n k) :
    observed t net q c a = some (target net q c a) ↔
      (c.dw → c.buffer = .off ∨ c.buffer = .add) := by
  unfold observed
  rw [distributed ht]
  cases b : c.buffer <;> cases w : c.dw <;>
    simp [b, w, target, rejected, aliasMain, write, hasDX, hasDW, hasDB, marked] <;>
    cases c.route <;> cases c.dx <;> cases c.db <;> simp [LinearOpsDist.reference]

#print axioms dispatch
#print axioms split_passes
#print axioms delivery
#print axioms training_iff
end JointOps
