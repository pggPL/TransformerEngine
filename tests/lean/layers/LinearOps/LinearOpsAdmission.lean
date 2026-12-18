-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsAdmission

namespace LinearOpsPublic

def supported (c : Ctor) :=
  decide (c.precision ≠ .other) && (c.one || match c.mode with
    | .single => true
    | .column => c.outputOK
    | .row => c.inputOK
    | .invalid => false)

def plan (c : Ctor) : Plan :=
  let mode := if c.one then Mode.single else c.mode
  let stage := match mode with
    | .column => if c.sp then Stage.columnSP else .column
    | .row =>
      if c.basic then (if c.sp then .rowSP else .row)
      else (if c.sp then .postReduceScatter else .postAllReduce)
    | _ => .single
  ⟨stage, decide (mode = .row), decide (mode = .column), !c.basic && c.bias⟩

set_option maxHeartbeats 1500000 in
theorem constructor_plan (c : Ctor) :
    constructed c = if supported c then some (plan c) else none := by
  rcases c with ⟨m, p, a, i, o, l, b, s⟩
  cases m <;> cases p <;> cases a <;> first | rfl |
    cases i <;> cases o <;> cases l <;> cases b <;> cases s <;> rfl

def ready (c : Call) :=
  !c.extra && !c.onMeta && !c.kw && !(c.jit && c.delayed) &&
    (!(c.main && c.dw && c.grad) || c.buffer)

theorem call_rules (c : Call) : allowed c = ready c := by
  simp only [allowed, ready]
  grind

structure Config where
  ctor : Ctor
  call : Call

def ModelScope (c : Config) : Prop :=
  c.ctor.basic = c.call.basic ∧ c.ctor.bias = c.call.bias

def ValidConfig (c : Config) : Prop := ModelScope c ∧ supported c.ctor ∧ ready c.call

def PythonAccepts (c : Config) : Prop :=
  (constructed c.ctor).isSome ∧ allowed c.call

theorem valid_iff_python (c : Config) :
    ValidConfig c ↔ ModelScope c ∧ PythonAccepts c := by
  unfold ValidConfig PythonAccepts
  rw [constructor_plan, call_rules]
  cases supported c.ctor <;> simp

def needsBackward (f : Flags) :=
  f.grad && (f.dx || f.dw || (!f.basic && f.bias && f.db))

theorem public_gradients (f : Flags) :
    active f = needsBackward f ∧
    hasDX f = (f.grad && (f.dx || f.dw)) ∧
    hasDW f = (f.grad && f.dw && (!f.main || f.overwrite)) ∧
    hasDB f = (needsBackward f && !f.basic && f.bias) ∧
    aliasesMain f = (f.grad && f.dw && f.main && f.overwrite) ∧
    marked f = (f.grad && f.dw && f.main && !f.overwrite) ∧
    compiled f = (f.jit && needsBackward f && (!f.main || !(f.dx || f.dw))) ∧
    preserved f = true := by
  simp only [active, hasDX, hasDW, hasDB, aliasesMain, marked, compiled, preserved, needsBackward]
  grind

theorem overwrite_iff (f : Flags) :
    (aliasesMain f = false ∧ marked f = (f.grad && f.dw && f.main)) ↔
      (f.grad && f.dw && f.main && f.overwrite) = false := by
  obtain ⟨_, _, _, _, h, g, _⟩ := public_gradients f
  rw [h, g]
  grind

#print axioms constructor_plan
#print axioms call_rules
#print axioms valid_iff_python
#print axioms public_gradients
#print axioms overwrite_iff
end LinearOpsPublic
