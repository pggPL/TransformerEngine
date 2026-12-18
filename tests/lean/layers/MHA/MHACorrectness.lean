-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMHACorrectness
import Mathlib.Algebra.Group.Basic
import Metadata

namespace MHA

structure Parameters (T : Type) where
  norm : T
  query : T
  key : T
  value : T
  qNorm : T
  kNorm : T
  dpa : T
  out : T
  bias : T

structure Cotangent (T : Type) where
  y : T
  bias : T
  norm : T

structure Gradient (T : Type) where
  hidden : T
  encoder : T
  params : Parameters T

structure Pull (T : Type) where
  zero : T
  plus : T → T → T
  norm : T → T × T
  query : T → T × T
  key : T → T × T
  value : T → T × T
  qNorm : T → T × T
  kNorm : T → T × T
  rope : T → T → T
  dpa : T → (T × T × T) × T
  out : T → T × T
  bias : T → T

variable {T R : Type} [AddCommMonoid R]

def unprepare (b : Pull T) (c : Config) (norm : T → T × T) (g pos : T) : T × T :=
  let n := if c.qkNorm then norm else fun x => (x, b.zero)
  let r := if c.rotary then fun x => b.rope x pos else id
  if c.normFirst then n (r g) else (r (n g).1, (n g).2)

def finish (b : Pull T) (c : Config) (q kv extra : T) : T × T × T :=
  let x := if c.cross then q else b.plus q kv
  let e := if c.cross then kv else b.zero
  if c.preNorm then
    let h := b.norm (if c.returnNorm then b.plus x extra else x)
    (h.1, e, h.2)
  else (x, e, b.zero)

def backward (b : Pull T) (c : Config) (a : Inputs T) (g : Cotangent T)
    (reuse : Bool) : Gradient T :=
  let o := b.out g.y
  let d := b.dpa o.1
  let q := unprepare b c b.qNorm d.1.1 a.qPos
  let k := unprepare b c b.kNorm d.1.2.1 a.kPos
  let packed := packGrad c.cross reuse q.1 k.1 d.1.2.2
  let dq := b.query packed.1
  let dk := b.key packed.2.1
  let dv := b.value packed.2.2
  let h := finish b c dq.1 (b.plus dk.1 dv.1) g.norm
  let bias := b.bias (if c.returnBias then g.bias else g.y)
  ⟨h.1, h.2.1, ⟨h.2.2, dq.2, dk.2, dv.2, q.2, k.2, d.2, o.2, bias⟩⟩

def Adj (pair : T → T → R) (f : T → T) (back : T → T × T) (w : T) : Prop :=
  ∀ x g, pair g (f x) = pair (back g).1 x + pair (back g).2 w

structure Adjoints (pair : T → T → R) (s : Spec T) (b : Pull T)
    (p : Parameters T) : Prop where
  zero : ∀ x, pair b.zero x = 0
  plus : ∀ u v x, pair (b.plus u v) x = pair u x + pair v x
  norm : Adj pair s.norm b.norm p.norm
  q : Adj pair s.q b.query p.query
  k : Adj pair s.k b.key p.key
  v : Adj pair s.v b.value p.value
  qNorm : Adj pair s.qNorm b.qNorm p.qNorm
  kNorm : Adj pair s.kNorm b.kNorm p.kNorm
  rope : ∀ g x pos, pair g (s.rotate x pos) = pair (b.rope g pos) x
  dpa : ∀ g q k v, pair g (s.dpa q k v) =
    pair (b.dpa g).1.1 q + pair (b.dpa g).1.2.1 k +
    pair (b.dpa g).1.2.2 v + pair (b.dpa g).2 p.dpa
  out : Adj pair s.out b.out p.out
  bias : ∀ g, pair g s.bias = pair (b.bias g) p.bias
  add : ∀ g x, pair g (s.add x s.bias) = pair g x + pair g s.bias

variable {s : Spec T} {pair : T → T → R} {b : Pull T} {p : Parameters T}

def outputPair (pair : T → T → R) (c : Config) (g : Cotangent T) : Output T → R
  | .single y => pair g.y y
  | .tuple [y, z] => pair g.y y + pair (if c.returnBias then g.bias else g.norm) z
  | .tuple [y, z, x] => pair g.y y + pair g.bias z + pair g.norm x
  | .tuple _ => 0

def inputPair (pair : T → T → R) (a : Inputs T) (p : Parameters T) (d : Gradient T) : R :=
  pair d.hidden a.hidden + pair d.encoder a.encoder + pair d.params.norm p.norm +
  pair d.params.query p.query + pair d.params.key p.key + pair d.params.value p.value +
  pair d.params.qNorm p.qNorm + pair d.params.kNorm p.kNorm + pair d.params.dpa p.dpa +
  pair d.params.out p.out + pair d.params.bias p.bias

theorem packGrad_correct (cross reuse : Bool) (q k v : T) :
    packGrad cross reuse q k v = (q, k, v) := by
  cases cross <;> cases reuse <;> rfl

section
variable (h : Adjoints pair s b p)
include h

private theorem prepare_pair (c : Config) (norm : T → T) (back : T → T × T)
    (w : T) (hn : Adj pair norm back w) (g x pos : T) :
    pair g (prepare s c norm x pos) =
      pair (unprepare b c back g pos).1 x + pair (unprepare b c back g pos).2 w := by
  cases n : c.qkNorm <;> cases r : c.rotary <;> cases f : c.normFirst <;>
    simp [prepare, unprepare, n, r, f, h.zero, h.rope, hn _ _]

private theorem finish_pair (c : Config) (a : Inputs T) (q kv g : T) :
    let x := if c.preNorm then s.norm a.hidden else a.hidden
    let d := finish b c q kv g
    pair q x + pair kv (if c.cross then a.encoder else x) +
        (if c.preNorm && c.returnNorm then pair g (s.norm a.hidden) else 0) =
      pair d.1 a.hidden + pair d.2.1 a.encoder + pair d.2.2 p.norm := by
  dsimp only
  rw [add_right_comm (pair _ a.hidden)]
  cases n : c.preNorm <;> cases e : c.cross <;> cases r : c.returnNorm <;>
    simp [finish, n, e, r, h.zero, ← h.norm _ _, h.plus]
  ac_rfl

private theorem output_pair (c : Config) (a : Inputs T) (g : Cotangent T) (ctx : T) :
    outputPair pair c g (output s c a ctx) =
      pair (b.out g.y).1 ctx + pair (b.out g.y).2 p.out +
      pair (b.bias (if c.returnBias then g.bias else g.y)) p.bias +
      (if c.preNorm && c.returnNorm then pair g.norm (s.norm a.hidden) else 0) := by
  cases n : c.preNorm <;> cases r : c.returnNorm <;> cases f : c.returnBias <;>
    simp [outputPair, output, n, r, f, h.add, h.bias, h.out _ _]

theorem backward_adjoint {m : Modules T} (linearized : Contracts m s)
    (c : Config) (a : Inputs T) (g : Cotangent T) (reuse : Bool) :
    outputPair pair c g (extracted m c a) = inputPair pair a p (backward b c a g reuse) := by
  rw [forward_correct linearized]
  simp only [reference, operands, output_pair h, h.dpa,
    prepare_pair h c _ _ _ h.qNorm, prepare_pair h c _ _ _ h.kNorm,
    h.q _ _, h.k _ _, h.v _ _, inputPair, backward, packGrad_correct]
  rw [← finish_pair h]
  simp only [h.plus]
  ac_rfl

end

theorem compiled_graph (m : Modules T) (c : Config) (a : Inputs T) :
    compiled m c a = extracted m c a := by
  rfl

structure Node where
  tensor : LinearMeta.Slot
  saved : List LinearMeta.Slot

structure ChildGradients (f r : Pull Node) : Prop where
  zero : f.zero = r.zero
  plus : ∀ x y, f.plus x y = r.plus x y
  norm : ∀ x, f.norm x = r.norm x
  query : ∀ x, f.query x = r.query x
  key : ∀ x, f.key x = r.key x
  value : ∀ x, f.value x = r.value x
  qNorm : ∀ x, f.qNorm x = r.qNorm x
  kNorm : ∀ x, f.kNorm x = r.kNorm x
  rope : ∀ x p, f.rope x p = r.rope x p
  dpa : ∀ x, f.dpa x = r.dpa x
  out : ∀ x, f.out x = r.out x
  bias : ∀ x, f.bias x = r.bias x

theorem fake_matches_real {real fake : Modules Node} {s : Spec Node}
    {f r : Pull Node} (hf : Contracts fake s) (hr : Contracts real s)
    (h : ChildGradients f r) (c : Config) (a : Inputs Node) (g : Cotangent Node)
    (realReuse fakeReuse : Bool) :
    compiledOperands fake c a = extractedOperands real c a ∧
    compiled fake c a = extracted real c a ∧
    backward f c a g fakeReuse = backward r c a g realReuse := by
  refine ⟨?_, ?_, ?_⟩
  · change extractedOperands fake c a = _
    rw [operands_correct hf.toProjections, operands_correct hr.toProjections]
  · rw [compiled_graph, forward_correct hf, forward_correct hr]
  · simp only [backward, finish, unprepare, packGrad_correct, h.zero, h.plus, h.norm, h.query,
      h.key, h.value, funext h.qNorm, funext h.kNorm, h.rope, h.dpa, h.out, h.bias]

#print axioms packGrad_correct
#print axioms backward_adjoint
#print axioms compiled_graph
#print axioms fake_matches_real
end MHA
