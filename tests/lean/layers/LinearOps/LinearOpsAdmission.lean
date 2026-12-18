-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsAdmission
import LinearOpsCorrectness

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

open TELinear Joint

def flags (f : Flags) : LinearOps.Flags :=
  ⟨f.basic, f.bias, true, f.dx && f.grad, f.dw && f.grad, f.db && f.grad,
    f.main, f.overwrite, f.fp8, false, false⟩

structure Guards where
  extra : Bool
  onMeta : Bool
  kw : Bool
  buffer : Bool

def localCall (f : Flags) (g : Guards) : Config :=
  ⟨⟨.single, .bf16, true, true, true, f.basic, f.bias, false⟩,
   ⟨g.extra, g.onMeta, g.kw, f.jit, false, f.main, g.buffer, f.grad, f.dw,
     f.basic, f.bias, f.dx, f.db⟩⟩

def compute (f : Flags) : LinearOpsMeta.Config where
  activation := .bf16
  mode := .local
  route := if f.basic then .basic else if f.bias then .fusion else .linear
  recipe := if f.fp8 then .current else .plain
  grad := if f.grad && f.dw then (if f.dx then .both else .weight)
    else if f.grad && f.dx then .input else if needsBackward f then .bias else .disabled
  amp := false
  nonTN := true

def Delivered (f : Flags) (d : LinearMeta.Dims) : Prop :=
  let slots := LinearOpsMeta.fake (compute f) d
  LinearOpsMeta.present slots.dx = hasDX f ∧
  LinearOpsMeta.present slots.dw = hasDW f ∧
  LinearOpsMeta.present slots.db = hasDB f

theorem delivered (f : Flags) (d : LinearMeta.Dims) (h : compiled f) :
    Delivered f d := by
  obtain ⟨_, dx, dw, db, _, _, jit, _⟩ := public_gradients f
  obtain ⟨x, w, b⟩ := LinearOpsMeta.deliveries (compute f) d
  unfold Delivered
  simp only [x, w, b, dx, dw, db]
  rw [jit] at h
  simp [compute, LinearOpsMeta.linearBackward, LinearOpsMeta.weightBackward,
    LinearOpsMeta.biasBackward, needsBackward] at *
  grind

variable {m n k : ℕ} {t : Tex n k}

structure Training (t : Tex n k) (f : Flags) (g : Guards) (a : LinearOps.Inputs m n k)
    (q : LinearOps.Quantizers m n k) (old : Mat n k) (device : ℕ) : Prop where
  admitted : PythonAccepts (localCall f g)
  result : LinearOps.extracted t (flags f) a q old = LinearOps.reference (flags f) a q old
  retained : preserved f = true
  protocol : aliasesMain f = false ∧ marked f = (f.grad && f.dw && f.main)
  metadata : let d : LinearMeta.Dims := ⟨m, [], k, n, 0, 1, device⟩
             LinearOpsMeta.real (compute f) d = LinearOpsMeta.fake (compute f) d ∧
               (compiled f → Delivered f d)

theorem training_iff (ht : TexContracts t) (f : Flags) (g : Guards) (a : LinearOps.Inputs m n k)
    (q : LinearOps.Quantizers m n k) (old : Mat n k) (device : ℕ) :
    Training t f g a q old device ↔
      ValidConfig (localCall f g) ∧ (f.grad && f.dw && f.main && f.overwrite) = false := by
  constructor
  · intro step
    exact ⟨(valid_iff_python _).mpr ⟨⟨rfl, rfl⟩, step.admitted⟩, (overwrite_iff f).mp step.protocol⟩
  · rintro ⟨valid, protocol⟩
    refine ⟨((valid_iff_python _).mp valid).2, ?_, (public_gradients f).2.2.2.2.2.2.2,
      (overwrite_iff f).mpr protocol, LinearOpsMeta.metadata _ _, delivered f _⟩
    apply (LinearOps.protocol_iff ht _ _ _ _).mpr
    simpa [LinearOps.overwriteWrite, flags, Bool.and_comm, Bool.and_left_comm, Bool.and_assoc]
      using protocol

#print axioms delivered
#print axioms training_iff
#print axioms constructor_plan
#print axioms call_rules
#print axioms valid_iff_python
#print axioms public_gradients
#print axioms overwrite_iff
end LinearOpsPublic
