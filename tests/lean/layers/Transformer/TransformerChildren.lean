-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedTransformerChildren
import Composition
import NormMLPAdmission

namespace TETransformer.Public
open Joint TELinear LayerComposition

def ValidConfig (c : Build) : Prop :=
  ¬c.invalid ∧ (c.accum → c.fused) ∧ (c.parallel → ¬(c.decoder || c.post || c.finalNorm))

theorem constructor (c : Build) : accepted c ↔ ValidConfig c := by
  unfold accepted ValidConfig
  grind

theorem call (c : Call) : allowed c ↔
    ¬c.invalidSelf ∧ ¬c.invalidCross ∧ ¬(c.tp && c.sp && c.short) ∧
    ¬(c.padSelf && c.badSelf) ∧ ¬(c.padCross && c.badCross) := by
  unfold allowed
  grind

def Wire.config (c : Wire) (path : Bool) : Config :=
  ⟨c.decoder && !c.parallel, c.post && !c.parallel, c.finalNorm && !c.parallel,
    c.parallel, c.bias, path⟩

theorem routing (w : Wire) (path : Bool) :
    let c := w.config path
    wire w = ⟨!c.finalNorm, c.decoder, w.fused && w.interleave, !c.parallel, c.post,
      c.bias, c.bias && c.parallel, w.rms, w.gated, w.centered, w.first⟩ := by
  simp [Wire.config, wire]
  grind

theorem communication (c : Comm) :
    let d := NormMLP.Public.overlap ⟨c.tp, c.sp, c.enable && c.ag, c.enable && c.rs,
      c.enable && c.rsD, c.enable && c.bulkD, c.enable && c.bulkW, false⟩
    comm c = ⟨d.seq, d.gather, d.scatter, d.grad, d.bulkD, d.bulkW⟩ := by
  simp [comm, NormMLP.Public.backend, NormMLP.Public.policy]
  grind

structure Feed (m k n h : ℕ) where
  ops : NormMLP.Layers m k n h
  cfg : NormMLP.Config
  args : NormMLP.Inputs m k n h
  first : Tex n k
  second : Tex k h

variable {m k n h : ℕ}

def repeatBias (b : Vec k) : Mat m k := fun _ j => b j

def Feed.stage (f : Feed m k n h) : Stage (Mat m k) where
  norm x := (NormMLP.normalize f.ops f.cfg {f.args with x}).y
  bias := repeatBias f.args.b₂
  core b x :=
    let z := forward x f.args.w₁ (if b then f.args.b₁ else 0)
    forward (f.ops.act f.cfg.act z) f.args.w₂ 0

def Feed.run (f : Feed m k n h) (post bias separate : Bool) (x : Mat m k) : Result (Mat m k) :=
  let c := {f.cfg with
    aux := post
    bias := if bias then (if separate then .returned else .applied) else .off}
  let raw := NormMLP.python f.ops f.first f.second c {f.args with x}
  ⟨raw.y, repeatBias (raw.returnedB.getD f.args.b₂), raw.returnedNorm.getD (f.stage.norm x)⟩

private theorem with_bias (x : Mat m h) (w : Mat k h) (b : Vec k) :
    forward x w b = forward x w 0 + repeatBias b := by
  funext i j
  simp [forward, repeatBias]

variable {f : Feed m k n h} {ops : Native (Mat m k)}

theorem feed (h₁ : TexContracts f.first) (h₂ : TexContracts f.second)
    (add : ∀ x y, ops.add x y = x + y) (post bias separate : Bool) (x : Mat m k) :
    f.run post bias separate x = f.stage.run ops true bias separate x := by
  cases bias <;> cases separate <;> cases post <;>
    simp [Feed.run, NormMLP.observed h₁ h₂, NormMLP.missing, Feed.stage, Stage.run, Stage.project, NormMLP.reference, NormMLP.preAct,
      NormMLP.normalize, add] <;> split <;> simp <;> apply with_bias

def Feed.configure (f : Feed m k n h) (w : Wire) : Feed m k n h :=
  let r := wire w
  {f with cfg := {f.cfg with rms := r.rms, centered := r.centered, act := if r.gated then .swiglu else .relu}}

theorem children {selfHead crossHead : Head (Mat m k)}
    (hs : Ready selfHead ops false) (hc : Ready crossHead ops true)
    (h₁ : TexContracts f.first) (h₂ : TexContracts f.second)
    (add : ∀ x y, ops.add x y = x + y)
    (finish : Mat m k → Mat m k) (t : Runtime) (w : Wire) (path : Bool) (x e : Mat m k) :
    pyForward ⟨selfHead.run none, fun a b r y z => crossHead.run (some z) a b r y,
      (f.configure w).run (wire w).aux, finish⟩ (pyResidual ops t) (w.config path) x e =
    reference ⟨selfHead.stage none, fun z => crossHead.stage (some z),
      {f with cfg := {f.cfg with rms := w.rms, centered := w.centered, act := if w.gated then .swiglu else .relu}} |>.stage, finish⟩
      ops t (w.config path) x e := by
  have hw : f.configure w = {f with cfg := {f.cfg with rms := w.rms, centered := w.centered, act := if w.gated then .swiglu else .relu}} := by
    simp [Feed.configure, routing w path]
  rw [← hw]
  apply transformer_correct
  exact ⟨stage_correct none hs, fun a b r y z => stage_correct (some z) hc a b r y,
    feed (f := f.configure w) h₁ h₂ add (wire w).aux, fun _ => rfl⟩

#print axioms constructor
#print axioms call
#print axioms routing
#print axioms communication
#print axioms feed
#print axioms children
end TETransformer.Public
