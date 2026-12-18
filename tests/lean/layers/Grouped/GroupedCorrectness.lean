-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Grouped
import LinearMath
import ExtractedGroupedCorrectness

namespace GroupedDerivative
open TEGrouped
noncomputable section

abbrev V (n : Nat) := Fin n → ℝ
abbrev W (n k : Nat) := TELinear.Mat n k

variable {n k : Nat}

def exactRows : Linear (V k) (V n) (W n k) where
  mul w x j := ∑ l, x l * w j l
  adj w g l := ∑ j, g j * w j l
  outer g x j l := g j * x l

def dot (a b : V n) := ∑ i, a i * b i
def pair (a b : List (V n)) := (a.zipWith dot b).sum
def shift {A : Type} [Add A] [SMul ℝ A] (t : ℝ) (a b : A) := a + t • b
def shiftRows (t : ℝ) (x u : List (V k)) := x.zipWith (shift t) u

def affine (bias : Bool) (w : W n k) (b : V n) (x : V k) :=
  if bias then exactRows.mul w x + b else exactRows.mul w x

private theorem row (bias : Bool) (x u : V k) (g : V n) (w v : W n k) (b z : V n) :
    HasDerivAt (fun t => dot g (affine bias (shift t w v) (shift t b z) (shift t x u)))
      (dot (exactRows.adj w g) u + TELinear.pair (exactRows.outer g x) v +
        (if bias then dot g z else 0)) 0 := by
  have h := TELinear.backward_exact (m := 1) (fun _ => x) (fun _ => u) w v
    (if bias then b else 0) (if bias then z else 0) (fun _ => g)
  cases bias <;>
    simpa [affine, shift, dot, exactRows, TELinear.pair, TELinear.dX, TELinear.dW,
      TELinear.db, TELinear.forward, TELinear.mm, TELinear.tr, Fin.sum_univ_one] using h

private theorem batch (bias : Bool) (x u : List (V k)) (g : List (V n))
    (w v : W n k) (b z : V n) (hu : x.length = u.length) (hg : x.length = g.length) :
    HasDerivAt (fun t => pair g ((shiftRows t x u).map
      (affine bias (shift t w v) (shift t b z))))
      (pair (g.map (exactRows.adj w)) u +
        TELinear.pair (g.zipWith exactRows.outer x).sum v +
        (if bias then dot g.sum z else 0)) 0 := by
  induction x generalizing u g with
  | nil =>
    have eu := List.eq_nil_of_length_eq_zero hu.symm
    have eg := List.eq_nil_of_length_eq_zero hg.symm
    subst u g
    simpa [pair, dot, TELinear.pair] using (hasDerivAt_const (0 : ℝ) (0 : ℝ))
  | cons a xs ih =>
    cases u with
    | nil => simp at hu
    | cons du us =>
      cases g with
      | nil => simp at hg
      | cons dy gs =>
        have rest := ih us gs (by simpa using hu) (by simpa using hg)
        have h := (row bias a du dy w v b z).fun_add rest
        simp only [shiftRows, pair, List.zipWith_cons_cons, List.map_cons, List.sum_cons]
        convert h using 1
        · rfl
        · cases bias <;> simp [pair, dot, TELinear.pair, add_mul, Finset.sum_add_distrib] <;> ring

abbrev P (n k : Nat) := Params (V n) (W n k)
abbrev Rows (k : Nat) := Fin 3 → List (V k)
abbrev O (n k : Nat) := Result (V k) (V n) (W n k)
abbrev Ops (n k : Nat) := Kernels (V k) (V n) (W n k)

def element {A : Type} [Zero A] (l : List (Option A)) (i : Fin 3) :=
  ((l[i.val]?).join).getD 0

private theorem indexed {A : Type} [Zero A] (f : Fin 3 → A) (i : Fin 3) :
    element ([0, 1, 2].map fun j => some (f j)) i = f i := by
  have h : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases h with rfl | rfl | rfl <;> rfl

def loss (p : P n k) (x : Rows k) (g : Rows n) (h : Fin 3 → V n) (i : Fin 3) (o : O n k) :=
  pair (g i) (cut (pack p x g) o.y i) + dot (h i) (element (o.returned.getD []) i)

def slope (c : Config) (p : P n k) (x u : Rows k) (g : Rows n) (h : Fin 3 → V n)
    (v : Fin 3 → W n k) (z : Fin 3 → V n) (i : Fin 3) (o : O n k) :=
  pair (cut (pack p x g) (o.dx.getD []) i) (u i) +
  TELinear.pair (element (delivered c.fuse o) i) (v i) +
  dot (element (biasDelivery o h) i) (z i)

variable {ops : Ops n k} (hk : Contract ops exactRows)

include hk in
private theorem loss_eq (c : Config) (p : P n k) (x : Rows k) (g : Rows n)
    (h : Fin 3 → V n) (i : Fin 3) (hg : ∀ j, (x j).length = (g j).length) :
    loss p x g h i (python ops c (pack p x g)) =
      pair (g i) ((x i).map (affine (c.bias && !c.ret) (p.weight i) (p.bias i))) +
      (if c.bias && c.ret then dot (h i) (p.bias i) else 0) := by
  let ys := fun j => (x j).map (affine (c.bias && !c.ret) (p.weight j) (p.bias j))
  have hy := cut_cat (pack p x g) ys (by intro j; simp [pack, ys]) i
  rw [grouped_correct hk c p x g hg]
  unfold loss
  rw [show (reference exactRows c p x g).y = cat ys from rfl, hy]
  congr 1
  cases hb : c.bias <;> cases hr : c.ret <;>
    simp only [reference, hb, hr, Bool.false_eq_true, Bool.false_and, Bool.true_and,
      ↓reduceIte, Option.getD_some, Option.getD_none]
  all_goals first | rw [indexed] | simp [element, dot]
  have hi : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases hi with rfl | rfl | rfl <;> simp

include hk in
private theorem slope_eq (c : Config) (p : P n k) (x u : Rows k) (g : Rows n)
    (h : Fin 3 → V n) (v : Fin 3 → W n k) (z : Fin 3 → V n) (i : Fin 3)
    (hg : ∀ j, (x j).length = (g j).length)
    (dx : c.dx = true) (dw : c.dw = true) (first : c.first = true) (fresh : c.prior = false) :
    slope c p x u g h v z i (python ops c (pack p x g)) =
      pair ((g i).map (exactRows.adj (p.weight i))) (u i) +
      TELinear.pair ((g i).zipWith exactRows.outer (x i)).sum (v i) +
      (if c.bias then dot (if c.ret then h i else (g i).sum) (z i) else 0) := by
  unfold slope
  rw [weight_delivery hk c p x g hg, bias_delivery hk c p x g hg h, grouped_correct hk c p x g hg]
  refine congrArg₂ (· + ·) (congrArg₂ (· + ·) ?_ ?_) ?_
  · have hd := cut_cat (pack p x g) (fun j => (g j).map (exactRows.adj (p.weight j)))
      (by intro j; simpa [pack] using hg j) i
    simp only [reference, dx, ↓reduceIte, Option.getD_some, hd]
  · cases c.fuse <;> simp only [dw, first, fresh, Bool.true_or, Bool.true_and,
      Bool.false_and, Bool.false_eq_true, ↓reduceIte, accumulate, indexed]
  · cases c.bias <;> simp only [Bool.false_eq_true, ↓reduceIte, indexed]
    simp [element, dot]

def move (p : P n k) (v : Fin 3 → W n k) (z : Fin 3 → V n) (t : ℝ) : P n k :=
  { p with
    weight := fun i => shift t (p.weight i) (v i)
    bias := fun i => shift t (p.bias i) (z i) }

include hk in
theorem layer_derivative (c : Config) (p : P n k) (x u : Rows k) (g : Rows n)
    (h : Fin 3 → V n) (v : Fin 3 → W n k) (z : Fin 3 → V n)
    (hu : ∀ j, (x j).length = (u j).length) (hg : ∀ j, (x j).length = (g j).length)
    (dx : c.dx = true) (dw : c.dw = true) (first : c.first = true) (fresh : c.prior = false) :
    HasDerivAt (fun t =>
      let a := move p v z t
      let rows := fun j => shiftRows t (x j) (u j)
      ∑ i, loss a rows g h i (python ops c (pack a rows g)))
      (∑ i, slope c p x u g h v z i (python ops c (pack p x g))) 0 := by
  refine HasDerivAt.fun_sum fun i _ => ?_
  have sizes : ∀ t j, (shiftRows t (x j) (u j)).length = (g j).length := by
    intro t j
    simp [shiftRows, ← hu j, ← hg j]
  have forward := fun t => loss_eq hk c (move p v z t) (fun j => shiftRows t (x j) (u j))
    g h i (sizes t)
  simp only [forward, slope_eq hk c p x u g h v z i hg dx dw first fresh]
  simp only [move]
  have main := batch (c.bias && !c.ret) (x i) (u i) (g i) (p.weight i) (v i)
    (p.bias i) (z i) (hu i) (hg i)
  have returned : HasDerivAt (fun t => dot (h i) (shift t (p.bias i) (z i))) (dot (h i) (z i)) 0 := by
    refine HasDerivAt.fun_sum fun j _ => ?_
    simpa [shift] using
      (((hasDerivAt_id' (0 : ℝ)).mul_const (z i j)).const_add (p.bias i j)).const_mul (h i j)
  cases hb : c.bias <;> cases hr : c.ret <;>
    first | simpa [hb, hr] using main | simpa [hb, hr] using main.fun_add returned

structure Batch (n k : Nat) where
  x : Rows k
  g : Rows n
  aligned : ∀ i, (x i).length = (g i).length

def Batch.update (a : Batch n k) (i : Fin 3) : W n k :=
  ((a.g i).zipWith exactRows.outer (a.x i)).sum

def fusedStep (kerns : Ops n k) (c : Config) (first : Bool) (p : P n k) (a : Batch n k) :=
  let cfg := { c with dw := true, fuse := true, first, overwrite := false }
  let o := python kerns cfg (pack p a.x a.g)
  { p with main := element (delivered true o) }

include hk in
private theorem fused_value (c : Config) (first : Bool) (p : P n k)
    (a : Batch n k) (i : Fin 3) :
    (fusedStep ops c first p a).main i =
      if first then a.update i else p.main i + a.update i := by
  let cfg := { c with dw := true, fuse := true, first, overwrite := false }
  change element (delivered cfg.fuse (python ops cfg (pack p a.x a.g))) i = _
  rw [weight_delivery hk cfg p a.x a.g a.aligned]
  cases first <;> simp only [cfg, Bool.true_and, Bool.or_false, ↓reduceIte,
    Bool.false_eq_true, accumulate, indexed, Batch.update]

include hk in
theorem main_grad_sum (c : Config) (p : P n k) (a : Batch n k) (rest : List (Batch n k))
    (i : Fin 3) :
    (rest.foldl (fusedStep ops c false) (fusedStep ops c true p a)).main i =
      ((a :: rest).map fun b => b.update i).sum := by
  have fold (bs : List (Batch n k)) (q : P n k) :
      (bs.foldl (fusedStep ops c false) q).main i =
        q.main i + (bs.map fun b => b.update i).sum := by
    induction bs generalizing q with
    | nil => simp
    | cons b tail ih => simp [ih, fused_value hk, add_assoc]
  simp [fold, fused_value hk]

#print axioms layer_derivative
#print axioms main_grad_sum
end
end GroupedDerivative

namespace GroupedMetadata

def expected (d : Dims) (c : Flags) : Report :=
  let plain := fun s => dense s .plainBF16 d.dev
  let group := fun s => dense s .groupedBF16 d.dev
  let idx := fun n => dense [n] .int64 d.dev
  let x := plain [d.rows, d.k]
  let w := plain [d.n, d.k]
  let b := plain [d.n]
  let oneW := c.grouped && c.sw
  let oneB := c.grouped && c.sb && c.bias
  let missing := List.replicate 3 Slot.absent
  let slices := ([0, 1, 2] : List (Fin 3)).map fun i => plain [d.sizes i, d.k]
  let weightSlots := fun active : Bool =>
    if oneW then [if active then plain [3, d.n, d.k] else .absent]
    else List.replicate 3 (if active then w else .absent)
  let biasSlots := List.replicate 3 b
  { out := plain [d.rows, d.n]
    returned := if !c.ret then [] else if oneB then [group [3, d.n]]
      else List.replicate 3 (if c.bias then b else plain [0])
    inputs := if c.grouped then
        [if c.dw then (if c.save then x else group [d.rows, d.k]) else .absent]
      else if !c.dw then missing else if c.save then [x, .absent, .absent] else slices
    weights := if oneW then [if c.dx then group [3, d.n, d.k] else .absent]
      else List.replicate 3 (if c.dx || !c.grouped then w else .absent)
    originals := if c.grouped then [] else missing
    biases := if c.bias && !c.grouped then biasSlots else []
    indices := if c.grouped then [idx 3, idx 4, idx 4, idx 4] else []
    dx := if c.dx then x else .absent
    dw := weightSlots (c.dw && !c.fuse && !c.delay)
    db := if !c.bias then [] else if oneB then [if c.ret then .absent else plain [3, d.n]]
      else if c.ret then missing else biasSlots
    stored := weightSlots (c.dw && !c.fuse && c.delay) }

theorem metadata {k : Children} (hk : Contract k) (d : Dims) (c : Flags) :
    python k d c = expected d c := by
  simp only [python, expected, hk.plain, hk.group, hk.split, hk.indices, Report.mk.injEq]
  refine ⟨trivial, ?_, ?_, ?_, ?_, ?_, trivial, trivial, ?_, ?_, ?_⟩
  · cases c.ret <;> cases c.bias <;> cases c.grouped <;> cases c.sb <;> rfl
  · cases c.grouped <;> cases c.dw <;> cases c.save <;> rfl
  · cases c.dx <;> cases c.grouped <;> cases c.sw <;> rfl
  · rfl
  · cases c.bias <;> cases c.grouped <;> rfl
  · cases c.dw <;> cases c.delay <;> cases c.fuse <;> cases c.grouped <;> cases c.sw <;> rfl
  · cases c.ret <;> cases c.bias <;> cases c.grouped <;> cases c.sb <;> rfl
  · cases c.dw <;> cases c.delay <;> cases c.fuse <;> cases c.grouped <;> cases c.sw <;> rfl

theorem fake_real {fake real : Children} (hf : Contract fake) (hr : Contract real)
    (d : Dims) (c : Flags) : python fake d c = python real d c := by
  rw [metadata hf, metadata hr]

#print axioms metadata
#print axioms fake_real
end GroupedMetadata
