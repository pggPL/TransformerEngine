-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Decisions
import Mathlib.Algebra.Group.Defs

namespace LinearState

namespace W

def reset (c : W) := c.overwrite || (c.known && c.first && !c.gpuFlag)

theorem scheduling (c : W) :
    c.called = c.dw ∧ c.now = (c.dw && !c.delay) ∧ c.pending = (c.dw && c.delay) ∧
    (c.now && c.pending) = false ∧ (c.now || c.pending) = c.dw ∧
    c.hooks = c.delay ∧ c.finalize = (c.now && c.dist) := by
  simp only [called, now, pending, hooks, finalize]
  grind

theorem destination (c : W) :
    c.toBuffer = (c.dw && c.fuse) ∧
    c.markedNow = (c.toBuffer && c.marked) ∧
    c.fromFSDP = (c.toBuffer && c.fsdp) ∧
    c.fromDist = (c.toBuffer && !c.fsdp && c.dist) ∧
    c.fromMain = (c.toBuffer && !c.fsdp && !c.dist) ∧
    c.retW = (c.now && !c.fuse && !(c.dist && c.consume)) := by
  simp only [toBuffer, markedNow, fromFSDP, fromDist, fromMain, retW, now]
  grind

theorem accumulate (c : W) :
    c.acc = (c.toBuffer && !c.dist && !c.reset) := by
  simp only [acc, toBuffer, reset]
  grind


end W

theorem B.routing (c : B) :
    (c.internal || c.post) = (c.bias && !c.returnB) ∧
    (c.internal && c.post) = false ∧ c.retX = c.dx := by
  simp only [B.internal, B.post, B.retX]
  grind

theorem B.fake_agrees (c : B) (eager : c.delay = false) (normal : c.debug = false) :
    c.fakeB = c.retB := by
  simp only [B.fakeB, B.retB, eager, normal]
  grind

theorem X.once (c : X) :
    (c.inGemm || c.after) = (c.dx && c.extra) ∧
    (c.inGemm && c.after) = false ∧
    c.inGemm = (c.dx && c.extra && c.same && !(c.col && c.multi) &&
               !c.out && !c.ub && !c.quant) := by
  simp only [X.inGemm, X.after]
  grind


variable {A : Type}

structure Buffers (A : Type) where
  main : A
  grad : Option A

structure Ops (A : Type) where
  fusedAdd : A → A → A
  gradAdd : A → A → A

structure Event (A : Type) where
  c : W
  delta : A

def assignGrad (op : Ops A) (s : Buffers A) (d : A) :=
  { s with grad := some (match s.grad with | none => d | some old => op.gradAdd old d) }


def spec (op : Ops A) (s : Buffers A) (e : Event A) : Buffers A :=
  if !e.c.dw then s
  else if !e.c.fuse then assignGrad op s e.delta
  else if e.c.reset then { s with main := e.delta }
  else { s with main := op.fusedAdd s.main e.delta }


def exactOps [AddMonoid A] : Ops A := ⟨(· + ·), (· + ·)⟩

#print axioms W.scheduling
#print axioms W.destination
#print axioms W.accumulate
#print axioms B.fake_agrees
#print axioms X.once
def Access.enabled (c : Access) := c.quant && !c.dist && !c.fsdp && (c.known || c.gpuFlag)
def Access.reuse (c : Access) :=
  c.enabled && c.present && c.compatible && (if c.gpuFlag then c.noop else !c.first)

theorem access_policy (c : Access) :
    c.passOld = (!c.dist && !c.fsdp && c.present && (c.gpuFlag || (c.known && (!c.first || !c.compiled)))) ∧
    c.useOld = c.reuse ∧
    c.newValue = (c.enabled && !c.reuse) ∧
    c.newObject = (c.enabled && !(c.passOld && c.compatible)) ∧
    c.hasEntry = (c.present || c.enabled) := by
  simp only [Access.enabled, Access.reuse, Access.passOld, Access.useOld,
    Access.newValue, Access.newObject, Access.hasEntry]
  grind

theorem dx_weight (mode : Operand) : mode.saved = (mode.override && !mode.dequant) := by
  rfl

#print axioms dx_weight
#print axioms access_policy
end LinearState

namespace Joint
open LinearState

structure Config where
  w : W
  bias : Bool
  returnB : Bool
  trainB : Bool
  row : Bool
  fp8 : Bool
  debug : Bool
  override : Bool
  dequant : Bool
  dx : Bool
  returnX : Bool
  same : Bool
  col : Bool
  multi : Bool
  out : Bool
  ub : Bool
  quantDX : Bool
  compatible : Bool
  noop : Bool
  compiled : Bool
  deriving Inhabited

def Config.b (c : Config) (prior : Bool) : B :=
  ⟨c.bias, c.returnB, c.row, c.w.dw, c.w.delay, c.w.split, prior, c.override,
   c.fp8, c.debug, c.trainB, c.dx⟩

def Config.x (c : Config) : X :=
  ⟨c.dx, c.returnX, c.same, c.col, c.multi, c.out, c.ub, c.quantDX⟩

def Config.access (c : Config) (present : Bool) : Access :=
  ⟨c.fp8 || c.debug, c.w.dist, c.w.fsdp, present, c.compatible, c.w.gpuFlag, c.noop,
   c.w.known, c.w.first, c.compiled⟩


def nowB (c : Config) :=
  c.trainB && ((c.b false).retB || (c.b false).post || (c.bias && c.returnB))

def writeB (c : Config) (prior : Bool) := ((c.b prior).setB, (c.b prior).addB)

def laterB (c : Config) := (writeB c false).1

theorem delayed_bias (c : Config) (p : Bool) :
    writeB c p = (laterB c && !p, laterB c && p) ∧
    (laterB c = true → c.w.pending = true) ∧
    (nowB c && laterB c) = false := by
  simp only [laterB, nowB, writeB, Config.b, B.setB, B.addB, B.retB, B.post, W.pending]
  grind

theorem bias_delivery (c : Config) :
    (nowB c || laterB c) = (c.bias && c.trainB) := by
  simp only [laterB, nowB, writeB, Config.b, B.setB, B.retB, B.post]
  grind

def selectW (c : Config) (p : Bool) :=
  let a := { c.w with prior := p }
  (a.toBuffer, a.acc, a.retW, a.setW, a.addW)

theorem weight_delivery (c : Config) (p : Bool) (owned : c.w.dist = false) :
    selectW c p = (c.w.dw && c.w.fuse, c.w.dw && c.w.fuse && !c.w.reset,
      c.w.dw && !c.w.delay && !c.w.fuse, c.w.dw && c.w.delay && !c.w.fuse && !p,
      c.w.dw && c.w.delay && !c.w.fuse && p) := by
  simp only [selectW, W.toBuffer, W.acc, W.retW, W.setW, W.addW, W.reset, owned, Prod.mk.injEq]
  grind

def scheduled (c : Config) := (c.w.now, c.w.pending, c.w.markedNow)

theorem schedule (c : Config) :
    scheduled c =
      (c.w.dw && !c.w.delay, c.w.dw && c.w.delay, c.w.dw && c.w.fuse && c.w.marked) := by
  simp [scheduled, W.now, W.pending, W.markedNow, Bool.and_assoc]

#print axioms delayed_bias
#print axioms bias_delivery
#print axioms weight_delivery
end Joint
