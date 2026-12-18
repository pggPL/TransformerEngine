-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMHAAttention
import DPAPacked
import Mathlib.Analysis.Calculus.Deriv.Basic

namespace AttentionTraining
open NormMeta DPAProof.Projection

def matrix (shape : List Nat) := plain (dense shape) "fp16" "gpu"

def layer :=
  let x := matrix [2,128,512]
  let saved := [ref "inp", ref "weight", ref "weight", none]
  [x, none] ++ saved ++ saved ++ [matrix [512,512], x, none]

def flatten : Option DPAProof.Meta → Slot
  | some ⟨b :: s :: tail, strides, .fp16, 0⟩ =>
    if strides = LinearMeta.contiguousStrides (b :: s :: tail) then
      matrix [b, s, tail.prod]
    else none
  | _ => none

def Fits (projections : List (List Slot)) (slots : List (Option DPAProof.Meta)) : Prop :=
  projections = [layer, layer, layer] ∧ slots = reference ∧
  flatten (slots[34]?.join) = ((projections[0]?.getD [])[0]?.join) ∧
  flatten (slots[40]?.join) = ((projections[1]?.getD [])[0]?.join) ∧
  flatten (slots[41]?.join) = ((projections[2]?.getD [])[11]?.join)

theorem metadata : Fits actual observed ∧ Fits kernel DPAProof.Projection.compiled ∧
    Fits fake shadow := by
  have fits : Fits [layer, layer, layer] reference := by
    obtain ⟨q, kv, y⟩ := DPAProof.Projection.boundary
    rw [slots.1] at q kv y
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩
    · rw [q]; rfl
    · rw [kv]; rfl
    · rw [y]; rfl
  rw [slots.1, slots.2.1, slots.2.2]
  exact ⟨fits, fits, fits⟩

theorem packed (storage stride shifted : Bool) :
    PackedDPA.Correct ⟨false, true, false, storage, stride, shifted⟩ 4 64 1 := by
  rw [PackedDPA.alias_iff _ _ _ _ (by decide) (by decide)]
  exact Or.inr rfl

variable {T R : Type} [Zero T] [AddMonoid R]

abbrev JVP (T : Type) := T → T → T → T → T

structure Projections (m : Ops T) (linear : JVP T) (pair : T → T → R) : Prop where
  gemm : ∀ x w dx dw g, pair g (linear x w dx dw) =
    pair (m.input w g) dx + pair (m.weight x g) dw
  split : ∀ k v t, pair (m.join k v) t = pair k (m.key t) + pair v (m.value t)

def operands (m : Ops T) (q kv : T) : DPAProof.Args T := ⟨q, m.key kv, m.value kv, 0, 0⟩

def point (m : Ops T) (a : Args T) :=
  operands m (m.forward a.x a.query) (m.forward a.encoder a.kv)

def directions (m : Ops T) (linear : JVP T) (a v : Args T) :=
  operands m (linear a.x a.query v.x v.query) (linear a.encoder a.kv v.encoder v.kv)

def product (pair : T → T → R) (u v : Args T) :=
  pair u.x v.x + pair u.query v.query + (pair u.encoder v.encoder + pair u.kv v.kv) +
    pair u.out v.out

def gradients (m : Ops T) (a : Args T) (c g : T) (dz : DPAProof.Args T) : Args T :=
  let kv := m.join dz.k dz.v
  ⟨m.input a.query dz.q, m.input a.kv kv, m.weight a.x dz.q,
    m.weight a.encoder kv, m.weight c g⟩

theorem public_contract {m : Ops T} {linear : JVP T} {pair : T → T → R}
    {o : DPAProof.Native T} {attention : DPAProof.Args T → T}
    {jvp : DPAProof.Args T → DPAProof.Args T → T}
    (native : DPAProof.Contracts o attention jvp pair) (proj : Projections m linear pair)
    (a v : Args T) (g : T) :
    let c := attention (point m a)
    let dc := jvp (point m a) (directions m linear a v)
    let r := compiled m o a g
    eager m o a g = r ∧ r.y = m.forward c a.out ∧
    r.grad = gradients m a c g (o.pull (point m a) c (m.input a.out g)) ∧
    product pair r.grad v = pair g (linear c a.out dc v.out) ∧
    Fits actual observed ∧ Fits kernel DPAProof.Projection.compiled ∧ Fits fake shadow := by
  let x := point m a
  let t := directions m linear a v
  let d := m.input a.out g
  let core := DPAProof.Projection.run o x d
  obtain ⟨fy, pull, bp⟩ := DPAProof.Projection.public_contract native x t d
  change core.out = attention x at fy
  change DPAProof.sumPair pair core.dx t = pair d (jvp x t) at bp
  simp only [DPAProof.sumPair, t, directions, operands, native.zeroRight, add_zero] at bp
  rw [add_assoc, ← proj.split, proj.gemm, proj.gemm] at bp
  refine ⟨?_, congrArg (fun z => m.forward z a.out) fy, ?_, ?_, metadata⟩
  · unfold eager compiled
    rw [(specialization o _ _).1]
  · change gradients m a core.out g core.dx = gradients m a (attention x) g (o.pull x (attention x) d)
    rw [fy, show core.dx = inputs (o.pull x (attention x) d) from pull]
    rfl
  · rw [proj.gemm]
    exact congrArg₂ (· + ·) bp (congrArg (fun z => pair (m.weight z g) v.out) fy)

variable {U : Type} [NormedAddCommGroup U] [NormedSpace ℝ U]

structure Smooth (m : Ops U) (linear : JVP U) (pair : U → U → ℝ)
    (attention : DPAProof.Args U → U) (jvp : DPAProof.Args U → DPAProof.Args U → U) : Prop where
  gemm : ∀ {x w : ℝ → U} {dx dw}, HasDerivAt x dx 0 → HasDerivAt w dw 0 →
    HasDerivAt (fun t => m.forward (x t) (w t)) (linear (x 0) (w 0) dx dw) 0
  key : ∀ {x : ℝ → U} {dx}, HasDerivAt x dx 0 → HasDerivAt (fun t => m.key (x t)) (m.key dx) 0
  value : ∀ {x : ℝ → U} {dx}, HasDerivAt x dx 0 →
    HasDerivAt (fun t => m.value (x t)) (m.value dx) 0
  dpa : ∀ {q k v : ℝ → U} {dq dk dv},
    HasDerivAt q dq 0 → HasDerivAt k dk 0 → HasDerivAt v dv 0 →
    HasDerivAt (fun t => attention ⟨q t, k t, v t, 0, 0⟩)
      (jvp ⟨q 0, k 0, v 0, 0, 0⟩ ⟨dq, dk, dv, 0, 0⟩) 0
  loss : ∀ (g : U) {x : ℝ → U} {dx}, HasDerivAt x dx 0 →
    HasDerivAt (fun t => pair g (x t)) (pair g dx) 0

theorem derivative {m : Ops U} {linear : JVP U} {pair : U → U → ℝ}
    {o : DPAProof.Native U} {attention : DPAProof.Args U → U}
    {jvp : DPAProof.Args U → DPAProof.Args U → U}
    (native : DPAProof.Contracts o attention jvp pair) (proj : Projections m linear pair)
    (laws : Smooth m linear pair attention jvp)
    (a : ℝ → Args U) (v : Args U) (g : U)
    (x : HasDerivAt (fun t => (a t).x) v.x 0)
    (e : HasDerivAt (fun t => (a t).encoder) v.encoder 0)
    (q : HasDerivAt (fun t => (a t).query) v.query 0)
    (kv : HasDerivAt (fun t => (a t).kv) v.kv 0)
    (w : HasDerivAt (fun t => (a t).out) v.out 0) :
    HasDerivAt (fun t => pair g (compiled m o (a t) g).y)
      (product pair (compiled m o (a 0) g).grad v) 0 := by
  have forward : (fun t => (compiled m o (a t) g).y) =
      fun t => m.forward (attention (point m (a t))) (a t).out := by
    funext t
    exact (public_contract native proj (a t) v g).2.1
  have packedKV := laws.gemm e kv
  have context := laws.dpa (laws.gemm x q) (laws.key packedKV) (laws.value packedKV)
  have loss := laws.loss g (laws.gemm context w)
  rw [(public_contract native proj (a 0) v g).2.2.2.1]
  change HasDerivAt (fun t => pair g ((fun s => (compiled m o (a s) g).y) t)) _ _
  rw [forward]
  exact loss

#print axioms derivative
#print axioms metadata
#print axioms packed
#print axioms public_contract
end AttentionTraining
