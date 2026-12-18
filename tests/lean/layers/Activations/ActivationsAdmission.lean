-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedActivationsAdmission

namespace ActivationPublic

def scaledGate : Kind → Bool
  | .ScaledSwiGLU | .ScaledSiTUGLU | .ScaledClampedQGeGLU => true
  | _ => false

def extra : Kind → Bool
  | .ScaledSReLU | .ScaledTanhSReLU | .SiLUGate => true
  | k => scaledGate k

def validCtor (c : Ctor) :=
  !(c.recompute && scaledGate c.kind) && (match c.kind with
    | .SiTUGLU | .ScaledSiTUGLU => c.firstOK && c.secondOK
    | .ScaledTanhSReLU => c.scaleOK
    | _ => true)

def validCall (c : Call) :=
  if extra c.kind then decide (c.arity = .one) && (decide (c.kind ≠ .SiLUGate) || c.matching)
  else decide (c.arity = .zero) && !c.kw && c.validType && (!c.jit || c.dense)

theorem constructor_rules (c : Ctor) : constructed c = validCtor c := by
  cases h : c.kind <;> simp [h, constructed, validCtor, scaledGate] <;> grind

theorem call_rules (c : Call) : allowed c = validCall c := by
  cases h : c.kind <;> simp [h, allowed, validCall, extra, scaledGate] <;> grind [Arity]

def ValidConfig (c : Ctor) (a : Call) : Prop :=
  c.kind = a.kind ∧ validCtor c ∧ validCall a

theorem valid_iff_python (c : Ctor) (a : Call) :
    ValidConfig c a ↔ c.kind = a.kind ∧ constructed c ∧ allowed a := by
  rw [constructor_rules, call_rules]
  rfl

def needsBackward (f : Flags) := f.grad && (f.dx || (extra f.kind && f.dr))

set_option maxHeartbeats 1500000 in
theorem public_gradients (f : Flags) :
    active f = needsBackward f ∧ hasDX f = needsBackward f ∧
    hasDR f = (needsBackward f && extra f.kind && (f.dr || decide (f.kind = .SiLUGate))) ∧
    aliasesInput f = (needsBackward f && (extra f.kind || !f.cache)) ∧
    cached f = (needsBackward f && !extra f.kind && f.cache) ∧
    compiled f = (f.jit && needsBackward f && !extra f.kind && !f.offload) ∧
    preserved f = true := by
  cases h : f.kind <;>
    simp [active, hasDX, hasDR, aliasesInput, cached, compiled, preserved, needsBackward,
      h, extra, scaledGate] <;> grind

#print axioms constructor_rules
#print axioms call_rules
#print axioms valid_iff_python
#print axioms public_gradients
end ActivationPublic
