-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import DPA
import MHA
import Transformer

namespace LayerComposition
open TETransformer
variable {T : Type}

structure Route (T : Type) where
  ops : DPA.Operations T T
  support : DPA.Support
  config : DPA.Config
  batch : Nat
  qLen : Nat
  kvLen : Nat

def Route.inputs (r : Route T) (q k v : T) : DPA.Inputs T :=
  ⟨q, k, v, r.batch, r.qLen, r.kvLen⟩

def Route.run (r : Route T) (q k v : T) : T :=
  (DPA.forward r.ops r.support r.config (r.inputs q k v)).getD q

structure Supported (r : Route T) (s : MHA.Spec T)
    (valid : DPA.Backend → DPA.Request T → Prop) : Prop where
  kernels : DPA.Contracts r.ops valid (fun a => s.dpa a.q a.k a.v)
  ready : ∃ b, DPA.preferred r.support r.config = some b
  legal : ∀ q k v b, DPA.available r.support b → valid b (DPA.request r.config (r.inputs q k v))

variable {r : Route T} {s : MHA.Spec T} {valid : DPA.Backend → DPA.Request T → Prop}

theorem attention (h : Supported r s valid) (q k v : T) :
    DPA.forward r.ops r.support r.config (r.inputs q k v) = some (s.dpa q k v) := by
  obtain ⟨b, hb⟩ := h.ready
  rw [DPA.forward_correct h.kernels _ _ _ (h.legal q k v), hb]
  rfl

theorem multihead (h : Supported r s valid) {m : MHA.Modules T}
    (proj : MHA.Projections {m with attend := r.run} s) (c : MHA.Config) (a : MHA.Inputs T) :
    MHA.extracted {m with attend := r.run} c a = MHA.reference s c a := by
  apply MHA.forward_correct
  refine ⟨proj, ?_⟩
  intro q k v
  exact congrArg (fun o => o.getD q) (attention h q k v)

structure Head (T : Type) where
  route : Route T
  config : MHA.Config
  qPos : T
  kPos : T
  modules : Bool → MHA.Modules T
  spec : Bool → MHA.Spec T

def Head.target (d : Head T) (n : Native T) (bias : Bool) : MHA.Spec T :=
  { d.spec bias with
    norm := (d.spec true).norm
    bias := (d.spec true).bias
    add := fun x y => if bias then n.add x y else x }

def Head.stage (d : Head T) (encoder : Option T) : Stage T where
  norm := (d.spec true).norm
  bias := (d.spec true).bias
  core b x :=
    let s := d.spec b
    let src := encoder.getD x
    let q := MHA.prepare s d.config s.qNorm (s.q x) d.qPos
    let k := MHA.prepare s d.config s.kNorm (s.k src) d.kPos
    s.out (s.dpa q k (s.v src))

def unpack (x bias : T) (separate : Bool) : MHA.Output T → Result T
  | .single y => ⟨y, bias, x⟩
  | .tuple [y, b, z] => ⟨y, b, z⟩
  | .tuple [y, t] => if separate then ⟨y, t, x⟩ else ⟨y, bias, t⟩
  | _ => ⟨x, bias, x⟩

def Head.run (d : Head T) (encoder : Option T) (norm bias separate : Bool) (x : T) : Result T :=
  let c := { d.config with
    cross := encoder.isSome
    preNorm := norm
    returnNorm := norm
    returnBias := separate }
  let m := {d.modules bias with attend := d.route.run}
  unpack x (d.spec true).bias separate
    (MHA.extracted m c ⟨x, encoder.getD x, d.qPos, d.kPos⟩)

structure Ready (d : Head T) (n : Native T) (cross : Bool) : Prop where
  mode : d.route.config.cross = cross
  supported : ∀ b, ∃ ok, Supported d.route (d.target n b) ok
  projections : ∀ b, MHA.Projections {d.modules b with attend := d.route.run} (d.target n b)

theorem stage_correct {d : Head T} {n : Native T} (e : Option T) (h : Ready d n e.isSome)
    (a b separate : Bool) (x : T) :
    d.run e a b separate x = (d.stage e).run n a b separate x := by
  obtain ⟨ok, supported⟩ := h.supported b
  simp only [Head.run, multihead supported (m := d.modules b) (h.projections b)]
  cases e <;> cases a <;> cases b <;> cases separate <;> rfl

theorem transformer {p : Children T} {n : Native T} {m : Model T} {selfHead crossHead : Head T}
    (selfReady : Ready selfHead n false) (crossReady : Ready crossHead n true)
    (mlp : ∀ b r x, p.mlp b r x = m.mlp.run n true b r x)
    (finish : ∀ x, p.finish x = m.finish x)
    (t : Runtime) (c : Config) (x e : T) :
    pyForward {p with
      attention := selfHead.run none
      cross := fun a b r y z => crossHead.run (some z) a b r y}
      (pyResidual n t) c x e =
    reference {m with
      attention := selfHead.stage none
      cross := fun z => crossHead.stage (some z)} n t c x e := by
  apply transformer_correct
  exact ⟨stage_correct none selfReady,
    fun a b r y z => stage_correct (some z) crossReady a b r y, mlp, finish⟩

#print axioms attention
#print axioms multihead
#print axioms stage_correct
#print axioms transformer
end LayerComposition
