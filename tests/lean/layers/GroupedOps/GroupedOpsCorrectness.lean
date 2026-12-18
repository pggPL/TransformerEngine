-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsCorrectness
import Fuser
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

namespace GroupedOps.Correctness

theorem fallback (batch backward compiling kw extra opaqueOK supported : Bool) {A : Type}
    (eager custom : A) :
    TEFuser.run
      (TEFuser.useCustom compiling (registered batch backward) kw extra opaqueOK supported)
      eager custom = eager := by
  cases batch <;> cases backward <;> exact TEFuser.unregistered ..

def axis (front : Bool) (middle : List ℕ) (n : ℕ) :=
  if front then 3 :: middle ++ [n] else middle ++ [3,n]

def batchSpec (c : Flags) (front : Bool) (middle : List ℕ) : Meta :=
  let x := bf (axis front middle 128)
  let w := bf [3,256,128]
  let saved := if c.save then x else bf (axis front [middle.prod] 128)
  let bias := if c.db then bf [3,256] else Slot.absent
  { y := bf (axis front middle 256)
    dx := x
    saved := [if c.dw then saved else .absent, w]
    params := [if c.dw && !c.fuse then w else .absent] ++ if c.bias then [bias] else []
    extras := []
    marked := c.dw && c.fuse }

theorem batch_metadata (c : Flags) (front : Bool) (middle : List ℕ)
    (h : middle = [] ∨ middle = [5] ∨ middle = [5,7]) :
    batchMeta c front middle = batchSpec c front middle := by
  rcases h with rfl | rfl | rfl <;> cases front <;> cases c <;>
    rename_i bias dw fuse db save scaled graph sw sb <;>
    cases bias <;> cases dw <;> cases fuse <;> cases db <;> cases save <;> rfl

def groupSpec (c : Flags) : Meta :=
  let sw := c.graph && c.sw
  let sb := c.graph && c.sb && c.bias
  let scaled := c.bias && c.scaled
  let offsets := if c.graph then [Slot.i64 4,.i32 3,.i64 4,.i64 4] else List.replicate 4 .absent
  let xs := if c.graph then [packed [384,128]] else [bf [128,128],bf [0,128],bf [256,128]]
  let ws := if sw then [packed [3,256,128]] else List.replicate 3 (bf [256,128])
  let wgrad := if sw then [bf [3,256,128]] else ws
  let dw := if c.dw && !c.fuse then wgrad else wgrad.map fun _ => Slot.absent
  let db := if sb then [bf [3,256]] else if c.bias then List.replicate 3 (bf [256]) else []
  { y := bf [384,256]
    dx := bf [384,128]
    saved := [.i64 3] ++ offsets ++ (if scaled then [fp [384]] else []) ++
      (if c.dw then xs else xs.map fun _ => .absent) ++ ws
    params := if sw && !sb then db ++ dw else dw ++ db
    extras := if scaled then [.absent, fp [384]] else [.absent]
    marked := c.dw && c.fuse }

theorem grouped_metadata (c : Flags) : groupMeta c = groupSpec c := by
  obtain ⟨bias,dw,fuse,db,save,scaled,graph,sw,sb⟩ := c
  cases bias <;> cases dw <;> cases fuse <;> cases scaled <;> cases graph <;>
    cases sw <;> cases sb <;> rfl

theorem batch_dispatch (c : Flags) (front : Bool) (middle : List ℕ)
    (h : middle = [] ∨ middle = [5] ∨ middle = [5,7])
    (backward compiling kw extra opaqueOK supported : Bool) (custom : Meta) :
    TEFuser.run (TEFuser.useCustom compiling (registered true backward) kw extra opaqueOK supported)
      (batchMeta c front middle) custom = batchSpec c front middle := by
  rw [fallback, batch_metadata c front middle h]

theorem group_dispatch (c : Flags) (backward compiling kw extra opaqueOK supported : Bool)
    (custom : Meta) :
    TEFuser.run
      (TEFuser.useCustom compiling (registered false backward) kw extra opaqueOK supported)
      (groupMeta c) custom = groupSpec c := by
  rw [fallback, grouped_metadata]

abbrev Vec (n : ℕ) := Fin n → ℝ
abbrev Mat (n k : ℕ) := Fin n → Vec k
variable {k n : ℕ}

def dot (a b : Vec n) := ∑ j, a j * b j
def pair (a b : Mat n k) := ∑ j, dot (a j) (b j)

def matrix : Linear (Vec k) (Vec n) (Mat n k) ℝ where
  apply w x j := dot (w j) x
  adj w g i := ∑ j, g j * w j i
  outer g x j i := g j * x i
  scale b s j := b j * s
  dot := dot

structure Row (k n : ℕ) where
  x : Vec k
  g : Vec n
  u : Vec k
  scale : ℝ
  ds : ℝ

structure Layer (k n : ℕ) where
  w : Mat n k
  v : Mat n k
  b : Vec n
  z : Vec n
  old : Mat n k

abbrev Input (k n : ℕ) := Params (Vec k) (Vec n) (Mat n k) ℝ
abbrev Out (k n : ℕ) := Result (Vec k) (Vec n) (Mat n k) ℝ

def along (a : Layer k n) (rs : List (Row k n)) (t : ℝ) : Input k n :=
  { x := rs.map fun r i => r.x i + t * r.u i
    g := rs.map Row.g
    w := fun j i => a.w j i + t * a.v j i
    b := fun j => a.b j + t * a.z j
    scales := rs.map fun r => r.scale + t * r.ds
    main := a.old }

def loss (rs : List (Row k n)) (ys : List (Vec n)) :=
  (List.zipWith dot (rs.map Row.g) ys).sum

def weightGrad (c : Config) (a : Layer k n) (out : Out k n) :=
  if c.fuse && c.dw then (if c.overwrite then out.main else out.main - a.old)
  else out.dw.getD 0

def delivered (c : Config) (a : Layer k n) (rs : List (Row k n)) (out : Out k n) :=
  (List.zipWith dot out.dx (rs.map Row.u)).sum + pair (weightGrad c a out) a.v +
  dot (out.db.getD 0) a.z + (List.zipWith (· * ·) (out.ds.getD []) (rs.map Row.ds)).sum

private theorem line (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t*b) b 0 := by
  simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const b).const_add a)

private theorem one (a : Layer k n) (r : Row k n) (s ds : ℝ) :
    HasDerivAt (fun t : ℝ => dot r.g (fun j =>
      (∑ i, (a.w j i + t*a.v j i) * (r.x i + t*r.u i)) +
      (a.b j + t*a.z j) * (s + t*ds)))
      (dot (matrix.adj a.w r.g) r.u + pair (matrix.outer r.g r.x) a.v +
        dot ((matrix (k := k)).scale r.g s) a.z + dot a.b r.g * ds) 0 := by
  have f : HasDerivAt (fun t : ℝ => dot r.g (fun j =>
      (∑ i, (a.w j i + t*a.v j i) * (r.x i + t*r.u i)) +
      (a.b j + t*a.z j) * (s + t*ds)))
      (∑ j, r.g j * ((∑ i, (a.v j i * r.x i + a.w j i * r.u i)) +
        (a.z j * s + a.b j * ds))) 0 := by
    unfold dot
    refine HasDerivAt.fun_sum fun j _ => HasDerivAt.const_mul _ ?_
    refine HasDerivAt.fun_add (HasDerivAt.fun_sum fun i _ => ?_) ?_
    · simpa using (line (a.w j i) (a.v j i)).fun_mul (line (r.x i) (r.u i))
    · simpa using (line (a.b j) (a.z j)).fun_mul (line s ds)
  convert f using 1
  simp only [matrix, pair, dot, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp only [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_add, Finset.mul_sum]
  have h : (∑ i, (r.g j * a.w j i * r.u i + r.g j * r.x i * a.v j i)) =
      ∑ i, r.g j * (a.v j i * r.x i + a.w j i * r.u i) := by
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h]
  ring

def projected (c : Config) (a : Layer k n) (rs : List (Row k n)) :=
  let p := along a rs 0
  (List.zipWith dot (p.g.map (matrix.adj a.w)) (rs.map Row.u)).sum +
    pair (p.g.zipWith matrix.outer p.x).sum a.v +
    (if c.bias then dot (if c.scaled then (p.g.zipWith (matrix (k := k)).scale p.scales).sum
                          else p.g.sum) a.z else 0) +
    (if c.bias && c.scaled then
      (List.zipWith (· * ·) (p.g.map (dot a.b)) (rs.map Row.ds)).sum else 0)

private theorem readback (c : Config) (a : Layer k n) (rs : List (Row k n))
    (hw : c.dw = false → a.v = 0) (hb : c.db = false → a.z = 0) :
    delivered c a rs (reference matrix c (along a rs 0)) = projected c a rs := by
  unfold delivered projected
  simp only [weightGrad, reference, along, matrix, zero_mul, add_zero]
  congr 1
  · congr 1
    · congr 1
      cases hd : c.dw
      · simp [hw hd, pair, dot]
      · cases c.fuse <;> cases c.overwrite <;> simp
    · cases h : c.db
      · simp [hb h, dot]
      · cases c.bias <;> simp [dot]
  · cases c.bias <;> cases c.scaled <;> simp

private theorem dot_add (a b c : Vec n) : dot (a + b) c = dot a c + dot b c := by
  simp [dot, add_mul, Finset.sum_add_distrib]

private theorem pair_add (a b c : Mat n k) : pair (a + b) c = pair a c + pair b c := by
  simp [pair, dot_add, Finset.sum_add_distrib]

private theorem dot_zero (x : Vec n) : dot (fun _ => 0) x = 0 := by simp [dot]

theorem ref_derivative (c : Config) (a : Layer k n) (rs : List (Row k n)) :
    HasDerivAt (fun t => loss rs (reference matrix c (along a rs t)).y)
      (projected c a rs) 0 := by
  induction rs with
  | nil =>
    simp [projected, along, loss, reference, pair, dot]
    exact hasDerivAt_const _ _
  | cons r rs ih =>
    let s := if c.bias then (if c.scaled then r.scale else 1) else 0
    let ds := if c.bias && c.scaled then r.ds else 0
    convert (one a r s ds).fun_add ih using 1
    · funext t
      cases h : c.bias <;> cases e : c.scaled <;>
        simp [s, ds, h, e, loss, reference, affine, along, matrix, dot]
    · cases h : c.bias <;> cases e : c.scaled <;>
        simp [s, ds, h, e, projected, along, matrix, dot_add, pair_add, dot_zero] <;> ring

theorem derivative (c : Config) (a : Layer k n) (rs : List (Row k n))
    (op : Input k n → Out k n) (correct : ∀ p, op p = reference matrix c p)
    (hw : c.dw = false → a.v = 0) (hb : c.db = false → a.z = 0) :
    HasDerivAt (fun t => loss rs (op (along a rs t)).y)
      (delivered c a rs (op (along a rs 0))) 0 := by
  simp only [correct, readback c a rs hw hb]
  exact ref_derivative c a rs

variable {kernels : Kernels (Vec k) (Vec n) (Mat n k) ℝ}

theorem batched_derivative (hk : Contract kernels matrix) (c : Config)
    (a : Layer k n) (rs : List (Row k n)) (hw : c.dw = false → a.v = 0)
    (hb : c.db = false → a.z = 0) :
    HasDerivAt (fun t => loss rs (batched kernels c (along a rs t)).y)
      (delivered c a rs (batched kernels c (along a rs 0))) 0 :=
  derivative { c with scaled := false } a rs (batched kernels c) (batched_correct hk c) hw hb

theorem grouped_derivative (hk : Contract kernels matrix) (c : Config)
    (a : Layer k n) (rs : List (Row k n)) (hw : c.dw = false → a.v = 0) :
    HasDerivAt (fun t => loss rs (grouped kernels c (along a rs t)).y)
      (delivered c a rs (grouped kernels c (along a rs 0))) 0 :=
  derivative { c with db := true } a rs (grouped kernels c) (grouped_correct hk c) hw (by simp)

def step (batch : Bool) (ops : Kernels (Vec k) (Vec n) (Mat n k) ℝ) :=
  if batch then batched ops else grouped ops

theorem accumulate (hk : Contract kernels matrix) (batch : Bool) (c : Config)
    (p q : Input k n) (hw : c.dw = true) (hf : c.fuse = true) :
    let first := step batch kernels c p
    let second := step batch kernels { c with overwrite := false } { q with main := first.main }
    let w₁ := (p.g.zipWith matrix.outer p.x).sum
    let w₂ := (q.g.zipWith matrix.outer q.x).sum
    first.dw = none ∧ second.dw = none ∧
      second.main = (if c.overwrite then w₁ else p.main + w₁) + w₂ := by
  cases batch <;> simp [step, batched_correct hk, grouped_correct hk, reference, hw, hf]

#print axioms batched_derivative
#print axioms grouped_derivative
#print axioms accumulate
#print axioms batch_dispatch
#print axioms group_dispatch
end GroupedOps.Correctness
