-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedActivationsAdmission
import Activations
import ActivationsCorrectness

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
  cases h : c.kind <;> simp [h, constructed, validCtor, scaledGate]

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

open TEActivation

def activation : Op → Kind × ActivationMeta.Op
  | .GELU => (.GELU, .GELU)
  | .GEGLU => (.GEGLU, .GEGLU)
  | .GLU => (.GLU, .GLU)
  | .QGELU => (.QGELU, .QGELU)
  | .QGEGLU => (.QGEGLU, .QGEGLU)
  | .ReLU => (.ReLU, .ReLU)
  | .ReGLU => (.ReGLU, .ReGLU)
  | .SReLU => (.SReLU, .SReLU)
  | .SReGLU => (.SReGLU, .SReGLU)
  | .SiLU => (.SiLU, .SiLU)
  | .SwiGLU => (.SwiGLU, .SwiGLU)
  | .SiTUGLU => (.SiTUGLU, .SiTUGLU)
  | .ClampedSwiGLU => (.ClampedSwiGLU, .ClampedSwiGLU)

def request (k : Op) (jit cache blocks : Bool) : Flags :=
  ⟨(activation k).1, true, true, false, jit, false, cache, blocks⟩

def compute (k : Op) (cache blocks : Bool) : ActivationMeta.Config :=
  ⟨.fp32, .native, true, cache, false, false, false, true, blocks, (activation k).2⟩

theorem public_correct {X Y S : Type} (n : Native X Y S) (p : Params)
    (x : X) (dy : Y) (roundTrip : X → X) (k : Op) (cache blocks : Bool)
    (c : Ctor) (a : Call) (valid : ValidConfig c a) (kind : c.kind = (activation k).1)
    (d : LinearMeta.Dims) :
    let f := request k a.jit cache blocks
    let m := compute k cache blocks
    let input := if k.blocks && blocks then n.unpack else id
    let saved := if cached f then roundTrip x else x
    let dx := n.backward k.grad dy (input saved) none (k.args p)
    a.kind = (activation k).1 ∧ constructed c ∧ allowed a ∧ hasDX f ∧ compiled f = a.jit ∧
    ActivationMeta.real m d = ActivationMeta.fake m d ∧
    ActivationMeta.aliasesInput (ActivationMeta.real m d).saved = aliasesInput f ∧
    plain n p ⟨none, none, roundTrip⟩ x dy k cache blocks =
      (n.forward k.kernel (input x) none (k.args p), if k.blocks && blocks then n.pack dx else dx) := by
  obtain ⟨matchKind, ctor, call⟩ := (valid_iff_python c a).mp valid
  have unary : extra (activation k).1 = false := by cases k <;> rfl
  obtain ⟨_, dx, _, ref, saved, jit, _⟩ := public_gradients (request k a.jit cache blocks)
  simp only [request, needsBackward, unary, Bool.and_false, Bool.or_false, Bool.and_true,
    Bool.true_and, Bool.not_false] at dx ref saved jit
  refine ⟨matchKind.symm.trans kind, ctor, call, dx, jit, ActivationMeta.metadata _ _, ?_, ?_⟩
  · rw [ActivationMeta.saved_alias]
    simpa [compute, request] using ref.symm
  · simp [plain_correct, request, saved]

def extraKind : ActivationMeta.Extra → Kind
  | .ScaledSReLU => .ScaledSReLU
  | .ScaledSwiGLU => .ScaledSwiGLU
  | .ScaledSiTUGLU => .ScaledSiTUGLU
  | .ScaledClampedQGeGLU => .ScaledClampedQGeGLU
  | .ScaledTanhSReLU => .ScaledTanhSReLU
  | .SiLUGate => .SiLUGate

open OpsMeta in
theorem public_extra {T : Type} {p : Ops T} {view : T → Info} (h : Contracts p view)
    (k : ActivationMeta.Extra) (train : Bool) (x r dy : T) (device : Nat)
    (c : Ctor) (a : Call) (valid : ValidConfig c a) (kind : c.kind = extraKind k)
    (hx : view x = ⟨.full, .fp32, device, .input⟩)
    (hr : view r = ⟨ActivationMeta.extraWidth k, .fp32, device, .extra⟩)
    (hg : view dy = ⟨ActivationMeta.gateWidth k, .fp32, device, .incoming⟩) :
    let f : Flags := ⟨extraKind k, true, true, train, a.jit, false, false, false⟩
    a.kind = extraKind k ∧ constructed c ∧ allowed a ∧ hasDX f ∧ aliasesInput f ∧ compiled f = false ∧
    run p view x r dy (ActivationMeta.eager k train) =
      [some (view dy).fresh, some (view x).fresh,
        if hasDR f then some (view r).fresh else none, some (view x), some (view r)] := by
  obtain ⟨matchKind, ctor, call⟩ := (valid_iff_python c a).mp valid
  refine ⟨matchKind.symm.trans kind, ctor, call, ?_⟩
  rw [ActivationMeta.eager_correct h k train x r dy device hx hr hg]
  simp only [(public_gradients _).2.1, (public_gradients _).2.2.1,
    (public_gradients _).2.2.2.1, (public_gradients _).2.2.2.2.2.1]
  cases a.jit <;> cases k <;> cases train <;> exact ⟨rfl, rfl, rfl, rfl⟩

#print axioms public_correct
#print axioms public_extra
#print axioms constructor_rules
#print axioms call_rules
#print axioms valid_iff_python
#print axioms public_gradients
end ActivationPublic
