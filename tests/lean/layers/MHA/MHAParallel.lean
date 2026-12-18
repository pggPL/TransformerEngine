-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMHACorrectness
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Group.Pi.Basic

namespace MHAParallel

def expected (c : Mode) (d : Dims) : Sizes :=
  let q := if c.sp then d.q / d.p else d.q
  let e := if c.sp then d.kv / d.p else d.kv
  let shape := some (q, d.width)
  ⟨[shape, if c.pre && c.extra then shape else none, shape,
     if c.cross then some (e, d.width) else none, if c.pre then shape else none],
    [some d.q, if c.cross then some d.kv else none, some d.q]⟩

theorem shapes (c : Mode) (d : Dims) (q : d.p ∣ d.q) (kv : d.p ∣ d.kv) :
    dimensions c d = expected c d := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _⟩ <;>
    simp [dimensions, expected, Nat.div_mul_cancel q, Nat.div_mul_cancel kv]

def full {X : Type} (n : Net X) (c : Mode) : X → X :=
  if c.sp then n.gather else id

def combine {X : Type} (n : Net X) (c : Mode) : X → X :=
  if c.sp then n.scatter else n.reduce

def used {X : Type} (b : Bool) (x : X) := if b then some x else none

def reference {X : Type} [Add X] (n : Net X) (k : Local X) (c : Mode) (a : Inputs X) :
    Result X :=
  let z := if c.pre then k.norm a.x else a.x
  let q := k.first (full n c z)
  let kv := k.kv (full n c a.enc)
  let y := combine n c (k.row (k.attend q (used c.cross kv)))
  let d := k.rowBack (full n c a.dy)
  let dx := combine n c (k.firstBack (k.firstGrad d))
  let dn := if c.extra then dx + a.extra else dx
  let de := combine n c (k.kvBack (k.kvGrad d))
  ⟨y, used (c.pre && c.extra) z, if c.pre then k.normBack dn else dx,
    used c.cross de, used c.pre dn⟩

theorem routes {X : Type} [Add X] (n : Net X) (k : Local X) (c : Mode) (a : Inputs X) :
    observed n k c a = reference n k c a := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _⟩ <;> rfl

abbrev Shards (p : Nat) (V : Type) := Fin p → V

variable {p : Nat} {V R : Type} [Add V] [AddCommMonoid R]

def summed (pair : V → V → R) (g x : Shards p V) := ∑ i, pair (g i) (x i)

def visible (pair : V → V → R) (c : Mode) (r : Fin p) (g x : Shards p V) :=
  if c.sp then summed pair g x else pair (g r) (x r)

def replicated (x : Shards p V) : Prop := ∀ i j, x i = x j

structure Collectives (pair : V → V → R) (n : Net (Shards p V)) (slice : Fin p → V → V) :
    Prop where
  symm : ∀ a b, pair a b = pair b a
  add : ∀ a b x, pair (a + b) x = pair a x + pair b x
  gather : ∀ x i g, pair g (n.gather x i) = ∑ j, pair (slice j g) (x j)
  scatter : ∀ g j x, pair (n.scatter g j) x = ∑ i, pair (slice j (g i)) x
  reduce : ∀ g j x, pair (n.reduce g j) x = ∑ i, pair (g i) x

structure Children (pair : V → V → R) (k : Local (Shards p V)) (c : Mode) : Prop where
  shared : ∀ x, replicated x → replicated (k.norm x)
  norm : ∀ (g x : Shards p V) i, pair (g i) (k.norm x i) = pair (k.normBack g i) (x i)
  first : ∀ (g x : Shards p V) i, pair (g i) (k.first x i) = pair (k.firstBack g i) (x i)
  kv : ∀ (g x : Shards p V) i, pair (g i) (k.kv x i) = pair (k.kvBack g i) (x i)
  row : ∀ (g x : Shards p V) i, pair (g i) (k.row x i) = pair (k.rowBack g i) (x i)
  dpa : ∀ (g q e : Shards p V) i, pair (g i) (k.attend q (used c.cross e) i) =
    pair (k.firstGrad g i) (q i) + if c.cross then pair (k.kvGrad g i) (e i) else 0

variable {pair : V → V → R} {n : Net (Shards p V)} {slice : Fin p → V → V}
  {k : Local (Shards p V)} {c : Mode}

private theorem dual (h : Collectives pair n slice) (r : Fin p) (g x : Shards p V)
    (shared : c.sp = false → replicated x) :
    summed pair g (full n c x) = visible pair c r (combine n c g) x := by
  cases hs : c.sp
  · simp only [summed, full, visible, combine, hs, Bool.false_eq_true, ite_false, id, h.reduce]
    exact Finset.sum_congr rfl fun i _ => congrArg (pair (g i)) (shared hs i r)
  · simp only [summed, full, visible, combine, hs, ite_true, h.gather, h.scatter]
    exact Finset.sum_comm

private theorem flip_view (h : Collectives pair n slice) (r : Fin p) (g x : Shards p V) :
    visible pair c r g x = visible pair c r x g := by
  unfold visible summed
  split
  · exact Finset.sum_congr rfl fun _ _ => h.symm _ _
  · exact h.symm _ _

private theorem row_pair (h : Collectives pair n slice) (b : Children pair k c)
    (r : Fin p) (g x : Shards p V) (shared : c.sp = false → replicated g) :
    visible pair c r g (combine n c (k.row x)) = summed pair (k.rowBack (full n c g)) x := by
  rw [flip_view h, ← dual h r _ g shared]
  exact Finset.sum_congr rfl fun _ _ => (h.symm _ _).trans (b.row _ _ _)

omit [Add V] in
private theorem local_pair (b : Children pair k c) (g x e : Shards p V) :
    summed pair g (k.attend (k.first x) (used c.cross (k.kv e))) =
      summed pair (k.firstBack (k.firstGrad g)) x +
        (if c.cross then summed pair (k.kvBack (k.kvGrad g)) e else 0) := by
  simp only [summed, b.dpa, b.first, b.kv, Finset.sum_add_distrib]
  cases hx : c.cross <;> simp


private theorem finish (h : Collectives pair n slice) (b : Children pair k c)
    (r : Fin p) (dx x e : Shards p V) :
    let z := if c.pre then k.norm x else x
    let dn := if c.extra then dx + e else dx
    visible pair c r dx z + (if c.pre && c.extra then visible pair c r e z else 0) =
      visible pair c r (if c.pre then k.normBack dn else dx) x := by
  have hn (g : Shards p V) : visible pair c r g (k.norm x) =
      visible pair c r (k.normBack g) x := by
    unfold visible summed
    split
    · exact Finset.sum_congr rfl fun _ _ => b.norm _ _ _
    · exact b.norm _ _ _
  have ha (z : Shards p V) : visible pair c r (dx + e) z =
      visible pair c r dx z + visible pair c r e z := by
    unfold visible summed
    split <;> simp [h.add, Finset.sum_add_distrib]
  dsimp only
  cases t : c.pre <;> cases u : c.extra <;> simp [← hn, ha]

def outputs (pair : V → V → R) (c : Mode) (r : Fin p) (a : Inputs (Shards p V))
    (o : Result (Shards p V)) :=
  visible pair c r a.dy o.y + (o.z.map (visible pair c r a.extra)).getD 0

def inputs (pair : V → V → R) (c : Mode) (r : Fin p) (a : Inputs (Shards p V))
    (o : Result (Shards p V)) :=
  visible pair c r o.dx a.x + (o.de.map (fun g => visible pair c r g a.enc)).getD 0

theorem input_adjoint (h : Collectives pair n slice) (b : Children pair k c)
    (r : Fin p) (a : Inputs (Shards p V))
    (hx : c.sp = false → replicated a.x)
    (he : c.sp = false → replicated a.enc)
    (hy : c.sp = false → replicated a.dy) :
    outputs pair c r a (observed n k c a) = inputs pair c r a (observed n k c a) := by
  have hz : c.sp = false → replicated (if c.pre then k.norm a.x else a.x) := by
    intro ht
    split
    · exact b.shared _ (hx ht)
    · exact hx ht
  rw [routes]
  simp only [outputs, inputs, reference, row_pair h b r a.dy _ hy, local_pair b,
    dual h r _ _ hz, dual h r _ _ he]
  rw [add_right_comm, ← finish h b]
  unfold used
  split_ifs <;> rfl

structure Directions (X : Type) where
  row : X
  first : X
  kv : X
  gamma : X
  beta : X

structure Trainable (pair : V → V → R) (k : Local (Shards p V))
    (v : Pull (Shards p V)) (c : Mode) (d : Directions (Shards p V)) : Prop where
  shared : ∀ x, replicated x → replicated (k.norm x)
  norm : ∀ (g x : Shards p V) i, pair (g i) (k.norm x i) =
    pair (k.normBack g i) (x i) +
    (pair (v.gamma g i) (d.gamma i) + pair (v.beta g i) (d.beta i))
  first : ∀ (g x : Shards p V) i, pair (g i) (k.first x i) =
    pair (k.firstBack g i) (x i) + pair (v.first g i) (d.first i)
  kv : ∀ (g x : Shards p V) i, pair (g i) (k.kv x i) =
    pair (k.kvBack g i) (x i) + pair (v.kv g i) (d.kv i)
  row : ∀ (g x : Shards p V) i, pair (g i) (k.row x i) =
    pair (k.rowBack g i) (x i) + pair (v.row g i) (d.row i)
  dpa : ∀ (g q e : Shards p V) i, pair (g i) (k.attend q (used c.cross e) i) =
    pair (k.firstGrad g i) (q i) + if c.cross then pair (k.kvGrad g i) (e i) else 0

variable {v : Pull (Shards p V)} {d : Directions (Shards p V)}

def parameters (pair : V → V → R) (c : Mode) (r : Fin p) (d : Directions (Shards p V))
    (w : Gradients (Shards p V)) :=
  summed pair w.row d.row + summed pair w.first d.first +
    (w.kv.map (fun g => summed pair g d.kv)).getD 0 +
    ((w.gamma.map (fun g => visible pair c r g d.gamma)).getD 0 +
     (w.beta.map (fun g => visible pair c r g d.beta)).getD 0)

theorem parameter_routes (n : Net (Shards p V)) (k : Local (Shards p V))
    (v : Pull (Shards p V)) (c : Mode) (a : Inputs (Shards p V)) :
    let g := full n c a.dy
    let t := k.rowBack g
    let dx := combine n c (k.firstBack (k.firstGrad t))
    let dn := if c.extra then dx + a.extra else dx
    gradients n k v c a =
      ⟨v.row g, v.first (k.firstGrad t), used c.cross (v.kv (k.kvGrad t)),
        used c.pre (v.gamma dn), used c.pre (v.beta dn)⟩ := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _⟩ <;> rfl

private theorem row_full (h : Collectives pair n slice) (b : Trainable pair k v c d)
    (r : Fin p) (g x : Shards p V) (shared : c.sp = false → replicated g) :
    visible pair c r g (combine n c (k.row x)) =
      summed pair (k.rowBack (full n c g)) x + summed pair (v.row (full n c g)) d.row := by
  rw [flip_view h, ← dual h r _ g shared]
  unfold summed
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => (h.symm _ _).trans (b.row _ _ _)

omit [Add V] in
private theorem local_full (b : Trainable pair k v c d) (g x e : Shards p V) :
    summed pair g (k.attend (k.first x) (used c.cross (k.kv e))) =
      (summed pair (k.firstBack (k.firstGrad g)) x + summed pair (v.first (k.firstGrad g)) d.first)
        + (if c.cross then summed pair (k.kvBack (k.kvGrad g)) e +
          summed pair (v.kv (k.kvGrad g)) d.kv else 0) := by
  simp only [summed, b.dpa, b.first, b.kv, Finset.sum_add_distrib]
  cases hx : c.cross <;> simp [Finset.sum_add_distrib]

private theorem norm_full (h : Collectives pair n slice) (b : Trainable pair k v c d)
    (r : Fin p) (dx x e : Shards p V) :
    let z := if c.pre then k.norm x else x
    let dn := if c.extra then dx + e else dx
    visible pair c r dx z + (if c.pre && c.extra then visible pair c r e z else 0) =
      visible pair c r (if c.pre then k.normBack dn else dx) x +
      (if c.pre then visible pair c r (v.gamma dn) d.gamma +
        visible pair c r (v.beta dn) d.beta else 0) := by
  have hn (g : Shards p V) : visible pair c r g (k.norm x) =
      visible pair c r (k.normBack g) x +
        (visible pair c r (v.gamma g) d.gamma + visible pair c r (v.beta g) d.beta) := by
    unfold visible summed
    split <;> simp [b.norm, Finset.sum_add_distrib]
  have ha (z : Shards p V) : visible pair c r (dx + e) z =
      visible pair c r dx z + visible pair c r e z := by
    unfold visible summed
    split <;> simp [h.add, Finset.sum_add_distrib]
  dsimp only
  cases t : c.pre <;> cases u : c.extra <;> simp [← hn, ha]

private theorem assemble (z u e kv row extra x params : R) (a : z + extra = x + params) :
    ((z + u) + (e + kv) + row) + extra = x + e + (row + u + kv + params) := by
  calc
    _ = z + extra + (e + row + u + kv) := by ac_rfl
    _ = _ := by rw [a]; ac_rfl

theorem training_adjoint (h : Collectives pair n slice) (b : Trainable pair k v c d)
    (r : Fin p) (a : Inputs (Shards p V))
    (hx : c.sp = false → replicated a.x)
    (he : c.sp = false → replicated a.enc)
    (hy : c.sp = false → replicated a.dy) :
    outputs pair c r a (observed n k c a) =
      inputs pair c r a (observed n k c a) + parameters pair c r d (gradients n k v c a) := by
  have hz : c.sp = false → replicated (if c.pre then k.norm a.x else a.x) := by
    intro ht
    split
    · exact b.shared _ (hx ht)
    · exact hx ht
  rw [routes, parameter_routes]
  simp only [outputs, inputs, parameters, reference, row_full h b r a.dy _ hy, local_full b,
    dual h r _ _ hz, dual h r _ _ he]
  have opt (flag : Bool) (x : Shards p V) (f : Shards p V → R) :
      ((used flag x).map f).getD 0 = if flag then f x else 0 := by cases flag <;> rfl
  have both (flag : Bool) (x y : R) :
      (if flag then x + y else 0) = (if flag then x else 0) + (if flag then y else 0) := by
    cases flag <;> simp
  simp only [opt, both]
  apply assemble
  rw [norm_full h b, both]

#print axioms training_adjoint
#print axioms parameter_routes
#print axioms shapes
#print axioms routes
#print axioms input_adjoint
end MHAParallel
