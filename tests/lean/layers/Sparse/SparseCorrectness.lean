-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparseCorrectness
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.BigOperators

noncomputable section
namespace Sparse.Check

def calls : Op → Call
  | .compress _ overlap _ =>
    let d := if overlap then "P/2" else "P/1"
    let n := if overlap then "2" else "1"
    ⟨["kv","gate","ape","cu","cc","ratio",d,n,"total"], ["kv","gate","ape","cu","cc"],
     ["kv","gate","ape","cu","cc","grad","ratio",d,n]⟩
  | .attend .. =>
    ⟨["q","kv","indices","sink","scale","0"], ["q","kv","out","lse","sink","indices"],
     ["q","kv","out","grad","lse","sink","indices","scale"]⟩
  | .rotary inplace =>
    ⟨[if inplace then "x" else "x.clone","cos","sin","left","right","cu","True","False"],
     ["cos","sin","cu"], ["grad.clone","cos","sin","left","right","cu","True","True"]⟩
  | _ => ⟨[],[],[]⟩

def python {V : Type} (zero : V) (k : Op) (f : Call → Triple V) : Triple V :=
  match k with
  | .compress _ false _ => plainPull f
  | .compress _ true _ => overlapPull f
  | .attend .. => attnPull f
  | .rotary true => rotateQPull zero f
  | .rotary false => rotatePull zero f
  | _ => f ⟨[],[],[]⟩

def reference {V : Type} (zero : V) (k : Op) (f : Call → Triple V) :=
  let v := f (calls k)
  match k with
  | .rotary _ => (v.1,zero,zero)
  | _ => v

theorem native_backward {V : Type} (zero : V) (k : Op) (f : Call → Triple V) :
    python zero k f = reference zero k f := by
  cases k <;> try rfl
  case compress _ overlap _ => cases overlap <;> rfl
  case rotary b => cases b <;> rfl

abbrev Vec (n : ℕ) := Fin n → ℝ
abbrev Dir (n : ℕ) := Bool → String → Vec n
abbrev Updates (n : ℕ) := List (Bool × String × Vec n)
variable {n : ℕ}

def dot (g x : Vec n) := ∑ i, g i * x i

structure Child (n : ℕ) where
  jvp : Expr → Vec n → Vec n → Vec n → Vec n
  vjp : Expr → Vec n → Call → Triple (Vec n)

def Adjoint (f : Child n) : Prop :=
  ∀ k a b c x y z g,
    let e := Expr.op k a b c
    let (u,v,w) := reference 0 k (f.vjp e g)
    dot g (f.jvp e x y z) = dot u x + (dot v y + dot w z)

def tangent (f : Child n) (d : Dir n) : Expr → Vec n
  | .fixed _ | .detached _ => 0
  | .leaf i name => d i name
  | .withData x _ => tangent f d x
  | .op k a b c => f.jvp (.op k a b c) (tangent f d a) (tangent f d b) (tangent f d c)

def reverse (f : Child n) : Expr → Vec n → Updates n
  | .fixed _, _ | .detached _, _ => []
  | .leaf i name, g => [(i,name,g)]
  | .withData x _, g => reverse f x g
  | .op k a b c, g =>
    let (u,v,w) := python 0 k (f.vjp (.op k a b c) g)
    reverse f a u ++ (reverse f b v ++ reverse f c w)

def score (d : Dir n) : Updates n → ℝ
  | [] => 0
  | (i,name,g) :: xs => dot g (d i name) + score d xs

theorem score_append (d : Dir n) (a b : Updates n) :
    score d (a ++ b) = score d a + score d b := by
  induction a with
  | nil => simp [score]
  | cons h t ih => rcases h with ⟨i,name,g⟩; simp [score, ih, add_assoc]

theorem adjoint {f : Child n} (h : Adjoint f) (d : Dir n) (x : Expr) (g : Vec n) :
    dot g (tangent f d x) = score d (reverse f x g) := by
  induction x generalizing g with
  | op k a b c i j l =>
    simp only [tangent, reverse, native_backward, score_append, ← i, ← j, ← l]
    exact h _ _ _ _ _ _ _ _
  | withData x data ih _ => exact ih g
  | _ => simp [tangent, reverse, score, dot]

def Delivered (f : Child n) (xs : List Expr) :=
  ∀ d (g : Expr → Vec n), (xs.map (fun x => dot (g x) (tangent f d x))).sum =
    score d (xs.flatMap fun x => reverse f x (g x))

theorem delivered {f : Child n} (h : Adjoint f) (xs : List Expr) : Delivered f xs := by
  intro d g
  induction xs with
  | nil => simp [score]
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, List.flatMap_cons, score_append, ih, adjoint h]

theorem sparse_gradients {f : Child n} (h : Adjoint f) (c : Config) (p w o : Bool)
    (width rows : Nat) (l : Layout) (m : Mode) :
    Delivered f (compressorRoots c p w o width rows) ∧ Delivered f (indexRoots c p w rows) ∧
    Delivered f (attentionRoots c l m) :=
  ⟨delivered h _, delivered h _, delivered h _⟩

def accumulated (role : Bool) (name : String) : Updates n → Vec n
  | [] => 0
  | (r,s,g) :: rest => (if role = r ∧ name = s then g else 0) + accumulated role name rest

def single (role : Bool) (name : String) (v : Vec n) : Dir n :=
  fun r s => if role = r ∧ name = s then v else 0

private theorem score_single (role : Bool) (name : String) (v : Vec n) (xs : Updates n) :
    score (single role name v) xs = dot (accumulated role name xs) v := by
  induction xs with
  | nil => simp [score, accumulated, dot]
  | cons u xs ih =>
    rcases u with ⟨r,s,g⟩
    rw [score, ih, accumulated]
    by_cases h : role = r ∧ name = s <;>
      simp [single,h,dot,add_mul,Finset.sum_add_distrib]

theorem gradient_at {f : Child n} (h : Adjoint f) (xs : List Expr) (g : Expr → Vec n)
    (role : Bool) (name : String) (v : Vec n) :
    (xs.map (fun x => dot (g x) (tangent f (single role name v) x))).sum =
      dot (accumulated role name (xs.flatMap fun x => reverse f x (g x))) v := by
  rw [delivered h xs (single role name v) g, score_single]

structure Point (n : ℕ) where
  fixed : String → Vec n
  base : Dir n
  apply : Expr → Triple (Vec n) → Vec n

def value (p : Point n) : Expr → Vec n
  | .fixed name => p.fixed name
  | .leaf role name => p.base role name
  | .withData x _ | .detached x => value p x
  | .op k a b c => p.apply (.op k a b c) (value p a, value p b, value p c)

def curve (p : Point n) (d : Dir n) : Expr → ℝ → Vec n
  | .fixed name, _ => p.fixed name
  | .leaf role name, t => p.base role name + t • d role name
  | .withData x _, t => curve p d x t
  | .detached x, _ => value p x
  | .op k a b c, t =>
    p.apply (.op k a b c) (curve p d a t, curve p d b t, curve p d c t)

theorem origin (p : Point n) (d : Dir n) (x : Expr) : curve p d x 0 = value p x := by
  induction x <;> simp_all [curve, value]

def Smooth (p : Point n) (f : Child n) : Expr → Prop
  | .fixed _ | .leaf .. | .detached _ => True
  | .withData x _ => Smooth p f x
  | .op k a b c =>
    let e := Expr.op k a b c
    Smooth p f a ∧ Smooth p f b ∧ Smooth p f c ∧
    ∃ D : Triple (Vec n) →L[ℝ] Vec n,
      HasFDerivAt (p.apply e) D (value p a, value p b, value p c) ∧
      ∀ u v w, D (u,v,w) = f.jvp e u v w

theorem chain {p : Point n} {f : Child n} (d : Dir n) {x : Expr} (smooth : Smooth p f x) :
    HasDerivAt (curve p d x) (tangent f d x) 0 := by
  induction x with
  | fixed name => exact hasDerivAt_const _ _
  | detached x => exact hasDerivAt_const _ _
  | leaf role name =>
    have v := ((hasDerivAt_id' (0 : ℝ)).smul_const (d role name)).const_add (p.base role name)
    rw [one_smul] at v
    exact v
  | withData _ _ ih _ => exact ih smooth
  | op k a b c i j l =>
    obtain ⟨ha,hb,hc,D,hD,applyD⟩ := smooth
    have children := (i ha).prodMk ((j hb).prodMk (l hc))
    rw [← origin p d a, ← origin p d b, ← origin p d c] at hD
    have step := hD.comp_hasDerivAt 0 children
    rw [applyD] at step
    exact step

def objective (p : Point n) (d : Dir n) (g : Expr → Vec n) (xs : List Expr) (t : ℝ) :=
  (xs.map (fun x => dot (g x) (curve p d x t))).sum

theorem derivative {p : Point n} {f : Child n} (h : Adjoint f)
    (xs : List Expr) (smooth : ∀ x ∈ xs, Smooth p f x) (d : Dir n) (g : Expr → Vec n) :
    HasDerivAt (objective p d g xs) (score d (xs.flatMap fun x => reverse f x (g x))) 0 := by
  rw [← delivered h xs d g]
  induction xs with
  | nil => exact hasDerivAt_const _ _
  | cons x xs ih =>
    have head : HasDerivAt (fun t => dot (g x) (curve p d x t)) (dot (g x) (tangent f d x)) 0 := by
      unfold dot
      refine HasDerivAt.fun_sum fun j _ => ?_
      exact (hasDerivAt_pi.mp (chain d (smooth x (by simp))) j).const_mul _
    exact head.add (ih fun y hy => smooth y (List.mem_cons_of_mem _ hy))

theorem parameter_derivative {p : Point n} {f : Child n} (h : Adjoint f)
    (xs : List Expr) (smooth : ∀ x ∈ xs, Smooth p f x) (g : Expr → Vec n)
    (role : Bool) (name : String) (v : Vec n) :
    HasDerivAt (objective p (single role name v) g xs)
      (dot (accumulated role name (xs.flatMap fun x => reverse f x (g x))) v) 0 := by
  rw [← score_single]
  exact derivative h xs smooth _ _

#print axioms origin
#print axioms chain
#print axioms derivative
#print axioms parameter_derivative

def belongs (index : Bool) : Expr → Bool
  | .leaf role _ => index == role
  | .detached _ | .fixed _ => true
  | .withData x _ => belongs index x
  | .op _ a b c => belongs index a && belongs index b && belongs index c

theorem recipients (f : Child n) (index : Bool) (x : Expr) (hx : belongs index x = true)
    (g : Vec n) : (reverse f x g).all (fun u => u.1 == index) = true := by
  induction x generalizing g with
  | leaf i name => simp [belongs] at hx; simp [reverse, hx]
  | fixed | detached => simp [reverse]
  | withData _ _ ih _ => exact ih hx g
  | op k a b c i j l =>
    simp [belongs] at hx
    simp [reverse, i hx.1.1, j hx.1.2, l hx.2]

theorem separated (c : Config) (l : Layout) :
    let (main, ctx) := pyAttention graph c l .aux hidden cu
    belongs false main = true ∧ (contextRoots ctx).all (belongs true) = true := by
  cases l <;> exact ⟨rfl,rfl⟩

theorem index_discrete (c : Config) (p : Bool) (total : Nat) (f : Child n) (g : Vec n) :
    reverse f (pyIndex graph c p false hidden residual cu cc total).1 g = [] := by
  cases p <;> rfl


private theorem absent (role : Bool) (name : String) (xs : Updates n)
    (other : xs.all (fun u => u.1 == !role) = true) :
    accumulated role name xs = 0 := by
  induction xs with
  | nil => rfl
  | cons u rest ih =>
    rcases u with ⟨index,key,g⟩
    simp only [List.all_cons, Bool.and_eq_true, beq_iff_eq] at other
    simp [accumulated, other.1, ih other.2]

def Inactive (p : Point n) (xs : List Expr) (role : Bool) : Prop :=
  ∀ name d g, HasDerivAt (objective p (single role name d) g xs) 0 0

private theorem inactive {p : Point n} {f : Child n} (h : Adjoint f)
    (xs : List Expr) (smooth : ∀ x ∈ xs, Smooth p f x)
    (role : Bool) (all : xs.all (belongs (!role)) = true) : Inactive p xs role := by
  intro name d g
  have grad := parameter_derivative h xs smooth g role name d
  have blank := absent role name (xs.flatMap fun x => reverse f x (g x))
  rw [blank, show dot (0 : Vec n) d = 0 by simp [dot]] at grad
  · exact grad
  · rw [List.all_eq_true]
    intro item hi
    obtain ⟨x,hx,itemx⟩ := List.mem_flatMap.mp hi
    exact List.all_eq_true.mp (recipients f _ x (List.all_eq_true.mp all x hx) (g x)) item itemx

theorem isolated {p : Point n} {f : Child n} (h : Adjoint f) (c : Config) (l : Layout)
    (smooth : ∀ x ∈ attentionRoots c l .aux, Smooth p f x) :
    let (main, ctx) := pyAttention graph c l .aux hidden cu
    Inactive p [main] true ∧ Inactive p (contextRoots ctx) false := by
  obtain ⟨main,aux⟩ := separated c l
  obtain ⟨first,extra⟩ := List.forall_mem_cons.mp smooth
  exact ⟨inactive h _ (List.forall_mem_singleton.mpr first) true (by rw [List.all_cons, Bool.and_eq_true]; exact ⟨main,rfl⟩),
    inactive h _ extra false aux⟩

#print axioms isolated

structure Slot where
  shape : List Int
  strides : List Int
  device : Nat
  dtype : String
  grad : Bool
  offset : Nat := 0

def strides : List Int → List Int
  | [] => []
  | _ :: xs => xs.prod :: strides xs

def dense (device : Nat) (shape : List Int) (dtype := "bf16") (grad := true) : Slot :=
  ⟨shape, strides shape, device, dtype, grad, 0⟩

def slab (d : Nat) (leading : List Int) (widths : List Nat) (i : Nat) : Slot :=
  let step := widths.sum
  ⟨leading ++ [Int.ofNat (widths[i]?.getD 0)], strides (leading ++ [Int.ofNat step]), d,
   "bf16", true, (widths.take i).sum⟩

def exchange : List Int → List Int
  | i :: j :: tail => j :: i :: tail
  | xs => xs

def swap (x : Slot) : Slot :=
  match x.shape with
  | a :: b :: xs =>
    let y := dense x.device (b :: a :: xs) x.dtype x.grad
    {y with strides := if a == 1 || b == 1 then exchange x.strides else y.strides}
  | _ => x

def tokenView (c : Config) : List Int → List Int
  | -1 :: tail => (c.tokens : Int) :: tail
  | shape => shape.map fun i => match i with
    | -1 => Int.ofNat (64 * 512 / c.groups)
    | other => other

def slots (c : Config) (d hidden main indexed : Nat) : Ops Slot where
  project tag x := dense d (x.shape.dropLast ++ [Int.ofNat (if tag == "out" then hidden else
    if tag == "up" then 64 * 512 else if tag == "indexQ" then c.heads * 128
    else if tag == "qkv" then c.qRank + 512
    else if tag == "index" then 2 * indexed + c.heads else 2 * main)])
  split x widths i := slab d x.shape.dropLast widths i
  norm _ x := dense d x.shape
  view x shape := dense d (tokenView c shape) x.dtype x.grad
  transpose := swap
  stop x := {x with grad := false}
  float x := {x with dtype := "fp32"}
  param name := dense d (if name == "sink" then [64] else []) "fp32"
  uniform b _ := dense d [↑(b+1)] "i32" false
  packed x _ := x
  zeroTail x _ _ := x
  compress x _ _ _ _ _ overlap rows :=
    let width := x.shape.getLast?.getD 0
    dense d [rows, if overlap then width / 2 else width]
  rope n _ _ := dense d [n] "fp32" false
  neg x := x
  rotate x _ _ _ := dense d x.shape
  select _ _ _ _ _ k _ _ _ _ := dense d [c.tokens,k] "i32" false
  attend q _ _ _ _ _ _ _ _ _ := dense d q.shape
  grouped x _ := dense d (x.shape.dropLast.dropLast ++ [Int.ofNat (c.groups * c.oRank)])

def prefixes (c : Config) (d : Nat) := dense d [↑(c.batch+1)] "i32" false

def input (c : Config) (d hidden : Nat) (l : Layout) :=
  dense d (match l with
    | .thd => [c.tokens,hidden]
    | .bshd => [c.batch,c.seq,hidden]
    | .sbhd => [c.seq,c.batch,hidden])

def indexContext (c : Config) (d total : Nat) :=
  (dense d [c.tokens,c.heads,128], dense d [total,128], dense d [c.tokens,c.heads])

def selected (c : Config) (d : Nat) := dense d [c.tokens,↑(min c.topK (c.seq / c.ratio))] "i32" false

def context (c : Config) (d total : Nat) : Context Slot :=
  let (q,k,w) := indexContext c d total
  ⟨q,k,w,selected c d, dense d [c.tokens,64,512] "bf16" false,
   dense d [c.tokens,512] "bf16" false, dense d [total,512] "bf16" false,
   dense d [64] "fp32" false⟩

def result (c : Config) (d hidden : Nat) (l : Layout) :=
  let y := input c d hidden l
  let singleton := (c.batch : Int) == 1 || (c.seq : Int) == 1
  match l with
  | .sbhd => {y with strides := if singleton then exchange (strides [c.batch,c.seq,hidden])
                               else y.strides}
  | _ => y

theorem attention_slots (c : Config) (d hidden : Nat) (l : Layout) (m : Mode) :
    let x := input c d hidden l
    let n := if l = .thd then c.tokens / c.ratio else c.batch * (c.seq / c.ratio)
    pyAttention (slots c d hidden (if m = .hca then 512 else 1024) 256) c l m x (prefixes c d) =
      (result c d hidden l, if m = .aux then some (context c d n) else none) := by
  cases l <;> cases m <;> rfl

theorem index_slots (c : Config) (d hidden total : Nat) (packed ctx : Bool) :
    let x := dense d (c.leading packed ++ [(hidden : Int)])
    let r := dense d (c.leading packed ++ [(c.qRank : Int)])
    let b := prefixes c d
    pyIndex (slots c d hidden 0 256) c packed ctx x r b b total =
      (selected c d, if ctx then some (indexContext c d total) else none) := by
  cases packed <;> cases ctx <;> rfl

theorem compressor_slots (c : Config) (d hidden total width : Nat) (packed weighted overlap : Bool) :
    let x := dense d (c.leading packed ++ [(hidden : Int)])
    let b := prefixes c d
    let dim := if overlap then (width : Int) / 2 else (width : Int)
    pyCompression (slots c d hidden width width) c packed weighted overlap width x b b total =
      (dense d [total,dim], if weighted then
        some (slab d (c.leading packed) [width,width,c.heads] 2) else none) := by
  cases packed <;> cases weighted <;> cases overlap <;> rfl

structure Record where
  result : Slot
  saved : List Slot
  grads : Triple (Option Slot)

structure Meta where
  source : Expr → Slot
  output : Op → Triple Slot → Slot
  saved : Op → Triple Slot → Slot → List String → List Slot
  backward : Op → Triple Slot → Slot → Call → Triple (Option Slot)

def extractedCall : Op → Call
  | .compress _ false _ => plainCall
  | .compress _ true _ => overlapCall
  | .rotary false => rotateCall
  | .rotary true => rotateQCall
  | .attend .. => attnCall
  | _ => ⟨[],[],[]⟩

theorem saved_names (k : Op) : extractedCall k = calls k := by
  cases k <;> try rfl
  case compress _ b _ => cases b <;> rfl
  case rotary b => cases b <;> rfl

def trace (m : Meta) : Expr → Slot × List Record
  | .leaf role tag => (m.source (.leaf role tag), [])
  | .fixed name => (m.source (.fixed name), [])
  | .detached x =>
    let (a,t) := trace m x
    ({a with grad := false}, t)
  | .withData x data =>
    let (a,t) := trace m x
    (a, t ++ (trace m data).2)
  | .op k a b c =>
    let (x,s) := trace m a
    let (y,t) := trace m b
    let (z,u) := trace m c
    let inputs := (x,y,z)
    let out := m.output k inputs
    let saves := m.saved k inputs out (extractedCall k).saved
    let grad := python none k (m.backward k inputs out)
    (out, ⟨out,saves,grad⟩ :: (s ++ t ++ u))

structure Compatible (real fake : Meta) : Prop where
  source : ∀ e, fake.source e = real.source e
  outputs : ∀ k a, fake.output k a = real.output k a
  saved : ∀ k a x, fake.saved k a x (calls k).saved = real.saved k a x (calls k).saved
  gradients : ∀ k a x,
    fake.backward k a x (calls k) = real.backward k a x (calls k)

theorem metadata {r f : Meta} (h : Compatible r f) (x : Expr) :
    trace f x = trace r x := by
  induction x with
  | leaf | fixed => simp [trace,h.source]
  | detached x ih => simp only [trace,ih]
  | withData x data ix idata => simp only [trace,ix,idata]
  | op k a b c i j l =>
    simp only [trace, i, j, l, saved_names, native_backward, reference, h.outputs, h.saved, h.gradients]

#print axioms attention_slots
#print axioms index_slots
#print axioms compressor_slots
#print axioms metadata
#print axioms saved_names
#print axioms gradient_at
#print axioms recipients
#print axioms separated
#print axioms index_discrete
#print axioms native_backward
#print axioms adjoint
#print axioms sparse_gradients

end Sparse.Check
