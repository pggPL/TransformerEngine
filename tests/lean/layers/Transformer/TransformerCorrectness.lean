-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedTransformerCorrectness
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Fintype.BigOperators

namespace TETransformer
namespace Reverse

inductive Role where
  | hidden | encoder | selfNorm | selfCore | selfBias | crossNorm | crossCore | crossBias
  | mlpNorm | mlpCore | mlpBias | finalNorm
  deriving DecidableEq

instance : Fintype Role where
  elems := {.hidden, .encoder, .selfNorm, .selfCore, .selfBias, .crossNorm, .crossCore,
    .crossBias, .mlpNorm, .mlpCore, .mlpBias, .finalNorm}
  complete := by intro i; cases i <;> simp

abbrev V (n : ℕ) := Fin n → ℝ
abbrev Bundle (n : ℕ) := Role → V n

structure Tape (n : ℕ) where
  curve : ℝ → V n
  tangent : V n
  pull : V n → Bundle n

variable {n : ℕ}

def dot (g x : V n) := ∑ i, g i * x i

def pairing (g d : Bundle n) := ∑ i, dot (g i) (d i)

def Diff (f : ℝ → V n) (v : V n) :=
  ∀ i, HasDerivAt (fun t => f t i) (v i) 0

def Sound (d : Bundle n) (a : Tape n) : Prop :=
  Diff a.curve a.tangent ∧ ∀ g, dot g a.tangent = pairing (a.pull g) d

def leaf (x d : Bundle n) (r : Role) : Tape n :=
  ⟨fun t i => x r i + t * d r i, d r, fun g s => if s = r then g else 0⟩

def const (x : V n) : Tape n := ⟨fun _ => x, 0, fun _ => 0⟩

def add (a b : Tape n) : Tape n :=
  ⟨fun t => a.curve t + b.curve t, a.tangent + b.tangent, fun g => a.pull g + b.pull g⟩

def scale (s : V n) (x : Tape n) : Tape n :=
  ⟨fun t i => s i * x.curve t i, fun i => s i * x.tangent i,
   fun g => x.pull (fun i => g i * s i)⟩

def expand (index : Fin n → Fin n) (x : Tape n) : Tape n :=
  ⟨fun t i => x.curve t (index i), fun i => x.tangent (index i),
    fun g => x.pull (fun j => ∑ i, if index i = j then g i else 0)⟩

variable {d : Bundle n} {a b : Tape n}

theorem source (x d : Bundle n) (r : Role) : Sound d (leaf x d r) := by
  constructor
  · intro i
    simpa [leaf] using (((hasDerivAt_id' (0 : ℝ)).mul_const (d r i)).const_add (x r i))
  · intro g
    simp only [pairing, leaf]
    rw [Finset.sum_eq_single r]
    · simp
    · intro i _ ne
      simp [ne, dot]
    · simp

theorem fixed (d : Bundle n) (x : V n) : Sound d (const x) := by
  constructor
  · exact fun _ => hasDerivAt_const _ _
  · simp [pairing, const, dot]

private theorem pair_add (x y d : Bundle n) :
    pairing (x + y) d = pairing x d + pairing y d := by
  simp [pairing, dot, add_mul, Finset.sum_add_distrib]

theorem fanIn (ha : Sound d a) (hb : Sound d b) : Sound d (add a b) := by
  constructor
  · exact fun i => (ha.1 i).fun_add (hb.1 i)
  · intro g
    simp only [add, pair_add, ← ha.2, ← hb.2]
    simp [dot, mul_add, Finset.sum_add_distrib]

theorem scaled (ha : Sound d a) (s : V n) : Sound d (scale s a) := by
  constructor
  · exact fun i => (ha.1 i).const_mul _
  · intro g
    simp only [scale, ← ha.2, dot, mul_assoc]

theorem broadcast (ha : Sound d a) (index : Fin n → Fin n) :
    Sound d (expand index a) := by
  constructor
  · exact fun i => ha.1 (index i)
  · intro g
    simp only [expand, ← ha.2, dot, Finset.sum_mul]
    symm
    rw [Finset.sum_comm]
    simp [ite_mul]

structure Kernel (n : ℕ) where
  run : V n → V n → V n → V n
  jvp : V n → V n → V n → V n → V n → V n → V n
  vjp : V n → V n → V n → V n → V n × V n × V n

def Contract (k : Kernel n) : Prop :=
  ∀ (x w e : ℝ → V n) u v r, Diff x u → Diff w v → Diff e r →
    let dz := k.jvp (x 0) (w 0) (e 0) u v r
    Diff (fun t => k.run (x t) (w t) (e t)) dz ∧
    ∀ g, let p := k.vjp (x 0) (w 0) (e 0) g
         dot g dz = dot p.1 u + dot p.2.1 v + dot p.2.2 r

def applyChild (k : Kernel n) (x w e : Tape n) : Tape n where
  curve t := k.run (x.curve t) (w.curve t) (e.curve t)
  tangent := k.jvp (x.curve 0) (w.curve 0) (e.curve 0) x.tangent w.tangent e.tangent
  pull g :=
    let p := k.vjp (x.curve 0) (w.curve 0) (e.curve 0) g
    x.pull p.1 + w.pull p.2.1 + e.pull p.2.2

theorem child {k : Kernel n} {e : Tape n} (hk : Contract k)
    (hx : Sound d a) (hw : Sound d b) (he : Sound d e) :
    Sound d (applyChild k a b e) := by
  obtain ⟨diff, adj⟩ := hk _ _ _ _ _ _ hx.1 hw.1 he.1
  refine ⟨diff, fun g => ?_⟩
  simp only [applyChild, pair_add, ← hx.2, ← hw.2, ← he.2]
  exact adj g

structure Network (n : ℕ) where
  k : Role → Kernel n
  broadcastIndex : Fin n → Fin n
  dropout : Nat → V n
  draw : Nat → V n
  floor : V n → V n
  keep : V n

noncomputable def ops (p : Network n) : Native (Tape n) where
  add := add
  dropout i train x := if train then scale (p.dropout i) x else x
  mul x y := scale (y.curve 0) x
  div x y := scale (fun i => (y.curve 0 i)⁻¹) x
  floor y := const (p.floor (y.curve 0))
  keep := const p.keep
  rand i := const (p.draw i)

def stage (p : Network n) (x d : Bundle n) (norm core bias : Role)
    (encoder : Tape n) : Stage (Tape n) where
  norm y := applyChild (p.k norm) y (leaf x d norm) (const 0)
  core _ y := applyChild (p.k core) y (leaf x d core) encoder
  bias := expand p.broadcastIndex (leaf x d bias)

def model (p : Network n) (x d : Bundle n) : Model (Tape n) where
  attention := stage p x d .selfNorm .selfCore .selfBias (const 0)
  cross e := stage p x d .crossNorm .crossCore .crossBias e
  mlp := stage p x d .mlpNorm .mlpCore .mlpBias (const 0)
  finish y := applyChild (p.k .finalNorm) y (leaf x d .finalNorm) (const 0)

def ValidStage (d : Bundle n) (s : Stage (Tape n)) : Prop :=
  (∀ a, Sound d a → Sound d (s.norm a)) ∧
  (∀ b a, Sound d a → Sound d (s.core b a)) ∧ Sound d s.bias

variable {p : Network n}

theorem validStage (hp : ∀ i, Contract (p.k i)) (x : Bundle n) (i j k : Role)
    (ha : Sound d a) : ValidStage d (stage p x d i j k a) :=
  ⟨fun _ hx => child (hp i) hx (source x d i) (fixed _ _),
   fun _ _ hx => child (hp j) hx (source x d j) ha,
   broadcast (source x d k) _⟩

theorem path (p : Network n) (i : Nat) (enabled train : Bool) (ha : Sound d a) :
    Sound d (dropPath (ops p) i enabled train a) := by
  unfold dropPath
  split
  · exact scaled (scaled ha _) _
  · exact ha

theorem residual (p : Network n) (t : Runtime) (i : Nat) (enabled : Bool)
    (ha : Sound d a) (hb : Sound d b) : Sound d (combine (ops p) t i enabled a b) := by
  apply fanIn ha
  apply path
  simp only [ops]
  split
  · exact scaled hb _
  · exact hb

theorem projected (p : Network n) {s : Stage (Tape n)} (hs : ValidStage d s)
    (bias : Bool) (ha : Sound d a) : Sound d (s.project (ops p) bias a) := by
  have hc := hs.2.1 bias a ha
  unfold Stage.project
  split
  · exact fanIn hc hs.2.2
  · exact hc

theorem serial (p : Network n) {s : Stage (Tape n)} (hs : ValidStage d s)
    (t : Runtime) (c : Config) (i : Nat) (norm enabled : Bool) (ha : Sound d a) :
    Sound d (block s (ops p) t c i norm enabled a) := by
  have hq : Sound d (if norm then s.norm a else a) := by
    split
    · exact hs.1 _ ha
    · exact ha
  apply residual _ _ _ _ _ (projected p hs c.bias hq)
  split
  · exact hq
  · exact ha

private theorem optional (flag : Bool) (ha : Sound d a) (hb : Sound d b) :
    Sound d (if flag then a else b) := by split <;> assumption

theorem graph (hp : ∀ i, Contract (p.k i)) (x d : Bundle n) (c : Config) (t : Runtime)
    {out : Tape n}
    (h : reference (model p x d) (ops p) t c (leaf x d .hidden) (leaf x d .encoder) = some out) :
    Sound d out := by
  have hx := source x d .hidden
  have sa := validStage hp x .selfNorm .selfCore .selfBias (fixed d 0)
  have sm := validStage hp x .mlpNorm .mlpCore .mlpBias (fixed d 0)
  have sc := validStage hp x .crossNorm .crossCore .crossBias (source x d .encoder)
  unfold reference at h
  split at h
  · split at h
    · contradiction
    · cases h
      exact residual _ _ _ _ hx (fanIn (projected p sa _ (sa.1 _ hx)) (projected p sm _ (sm.1 _ hx)))
  · cases h
    have hu := serial p sa t c 0 (!c.finalNorm) c.path hx
    have hv := optional c.decoder (serial p sc t c 1 true false hu) hu
    have hy := serial p sm t c (if c.decoder then 2 else 1) true c.path hv
    exact optional c.finalNorm (child (hp .finalNorm) hy (source x d .finalNorm) (fixed d 0)) hy

theorem derivative (h : Sound d a) (g : V n) :
    HasDerivAt (fun t => dot g (a.curve t)) (pairing (a.pull g) d) 0 := by
  rw [← h.2]
  exact HasDerivAt.fun_sum fun i _ => (h.1 i).const_mul _

theorem transformer_backward {q : Children (Tape n)} (x d : Bundle n)
    (hp : ∀ i, Contract (p.k i)) (hq : Contracts q (ops p) (model p x d))
    (c : Config) (t : Runtime) (out : Tape n)
    (run : pyForward q (pyResidual (ops p) t) c (leaf x d .hidden) (leaf x d .encoder) = some out)
    (g : V n) : HasDerivAt (fun r => dot g (out.curve r)) (pairing (out.pull g) d) 0 := by
  rw [transformer_correct hq] at run
  exact derivative (graph hp x d c t run) g

theorem dropPath_backward (p : Network n) (x d : Bundle n) (i : Nat) (enabled train : Bool)
    (g : V n) :
    let out := pyDropPath (ops p) i enabled train (leaf x d .hidden)
    HasDerivAt (fun r => dot g (out.curve r)) (pairing (out.pull g) d) 0 := by
  rw [dropPath_correct]
  exact derivative (path p i enabled train (source x d .hidden)) g

#print axioms transformer_backward
#print axioms dropPath_backward
end Reverse
namespace Shapes

structure Slot where
  shape : List Nat
  strides : List Nat
  dtype : String
  device : String
  aliasOf : Option Nat

structure Metadata where
  result : Slot
  saved : List (Option Slot)
  gradients : Reverse.Role → Option Slot

structure Backend (T : Type) where
  read : T → Metadata
  native : Native T
  child : Children T

variable {X Y : Type} {r : Backend X} {f : Backend Y}

def EqMeta (r : Backend X) (f : Backend Y) (x : X) (y : Y) := r.read x = f.read y

def Unary (r : Backend X) (f : Backend Y) (g : X → X) (h : Y → Y) : Prop :=
  ∀ {x y}, EqMeta r f x y → EqMeta r f (g x) (h y)

def Binary (r : Backend X) (f : Backend Y) (g : X → X → X) (h : Y → Y → Y) : Prop :=
  ∀ {x y a b}, EqMeta r f x y → EqMeta r f a b → EqMeta r f (g x a) (h y b)

def SameResult (r : Backend X) (f : Backend Y) (x : Result X) (y : Result Y) : Prop :=
  EqMeta r f x.out y.out ∧ EqMeta r f x.bias y.bias ∧ EqMeta r f x.normalized y.normalized

structure Local (r : Backend X) (f : Backend Y) : Prop where
  attention : ∀ n b sep {x y}, EqMeta r f x y →
    SameResult r f (r.child.attention n b sep x) (f.child.attention n b sep y)
  cross : ∀ n b sep {x y a e}, EqMeta r f x y → EqMeta r f a e →
    SameResult r f (r.child.cross n b sep x a) (f.child.cross n b sep y e)
  mlp : ∀ b sep {x y}, EqMeta r f x y →
    SameResult r f (r.child.mlp b sep x) (f.child.mlp b sep y)
  finish : Unary r f r.child.finish f.child.finish
  add : Binary r f r.native.add f.native.add
  mul : Binary r f r.native.mul f.native.mul
  div : Binary r f r.native.div f.native.div
  floor : Unary r f r.native.floor f.native.floor
  keep : EqMeta r f r.native.keep f.native.keep
  rand : ∀ i, EqMeta r f (r.native.rand i) (f.native.rand i)
  dropout : ∀ i train, Unary r f (r.native.dropout i train) (f.native.dropout i train)

theorem path (h : Local r f) (i : Nat) (enabled train : Bool) :
    Unary r f (pyDropPath r.native i enabled train) (pyDropPath f.native i enabled train) := by
  intro x y he
  rw [dropPath_correct, dropPath_correct]
  unfold dropPath
  split
  · exact h.mul (h.div he h.keep) (h.floor (h.add h.keep (h.rand i)))
  · exact he

theorem merge (h : Local r f) (t : Runtime) (i : Nat) (enabled : Bool)
    {x a b : X} {u c d : Y} (hx : EqMeta r f x u) (ha : EqMeta r f a c)
    (hb : EqMeta r f b d) :
    EqMeta r f (pyResidual r.native t i enabled x (some b) a)
      (pyResidual f.native t i enabled u (some d) c) := by
  rw [residual_correct, residual_correct]
  have hp := path h i enabled t.training (h.dropout i t.training (h.add hx hb))
  rw [dropPath_correct, dropPath_correct] at hp
  exact h.add ha hp

theorem mergeNone (h : Local r f) (t : Runtime) (i : Nat) (enabled : Bool)
    {x a : X} {u c : Y} (hx : EqMeta r f x u) (ha : EqMeta r f a c) :
    EqMeta r f (pyResidual r.native t i enabled x none a)
      (pyResidual f.native t i enabled u none c) := by
  rw [residual_correct, residual_correct]
  have hp := path h i enabled t.training (h.dropout i t.training hx)
  rw [dropPath_correct, dropPath_correct] at hp
  exact h.add ha hp

set_option maxHeartbeats 1500000 in
theorem transformer_metadata (h : Local r f) (c : Config) (t : Runtime)
    {x e : X} {y z : Y} (hx : EqMeta r f x y) (he : EqMeta r f e z) :
    (pyForward r.child (pyResidual r.native t) c x e).map r.read =
      (pyForward f.child (pyResidual f.native t) c y z).map f.read := by
  rcases c with ⟨decoder, post, final, parallel, bias, usePath⟩
  cases decoder <;> cases post <;> cases final <;> cases parallel <;> cases bias <;>
    cases usePath <;> simp only [pyForward, Option.map, Option.some.injEq]
  all_goals
    change EqMeta r f _ _
    repeat' first
      | exact hx
      | exact he
      | apply h.finish
      | apply merge h
      | apply mergeNone h
      | apply (h.attention _ _ _ hx).1
      | apply (h.attention _ _ _ hx).2.1
      | apply (h.attention _ _ _ hx).2.2
      | apply (h.cross _ _ _ _ he).1
      | apply (h.cross _ _ _ _ he).2.1
      | apply (h.cross _ _ _ _ he).2.2
      | apply (h.mlp _ _ _).1
      | apply (h.mlp _ _ _).2.1
      | apply (h.mlp _ _ _).2.2

theorem mask_and_alias (d : Dims) (enabled train : Bool) :
    pyOps d enabled train =
      if enabled && train then
        ([.rand [d.s, 1, 1], .shift, .floorInPlace, .scale, .mul], false)
      else ([], true) := by
  cases enabled <;> cases train <;> rfl

#print axioms mask_and_alias
#print axioms path
#print axioms transformer_metadata

end Shapes

end TETransformer
