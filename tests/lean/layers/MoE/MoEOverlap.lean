-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoEOverlap
import MoECorrectness

noncomputable section

namespace MoE.Overlap

theorem storage (mx first second : Bool) :
    stash mx first second = activations mx first second ++ persistent mx ∧
    offload mx first second = [(activations mx first second).filter (· != "_"), persistent mx] ∧
    gemm mx first second = backward mx first second := by
  cases mx <;> cases first <;> cases second <;> exact ⟨rfl,rfl,rfl⟩

theorem weight (mode : Mode) :
    dest mode = ⟨if mode = .frozen then "none" else if mode = .regular then "new" else "main",
      decide (mode = .accumulate), decide (mode = .overwrite ∨ mode = .accumulate),
      decide (mode = .regular)⟩ := by
  cases mode <;> rfl

theorem schedule (eager train : Bool) :
    calls eager train = (if eager then ["prepare"] else []) ++ ["dispatch","combine"] ++
      (if train then ["combineB","dispatchB"] else []) := by
  cases eager <;> cases train <;> rfl

theorem gradients (dx external : Bool) :
    reverse dx external =
      [if external then "copy" else "zero", slot dx "dx", slot dx "dw"] := by
  cases dx <;> cases external <;> rfl

theorem scale_location (mx : Bool) : scale mx = slot mx "routing" := by
  cases mx <;> rfl

variable {m n : Nat}

def scaled (mx : Bool) (out : Vec n →ₗ[ℝ] Vec m) (act : Vec n) (w : ℝ) :=
  if scale mx = "_" then out (w • act) else w • out act

theorem weighting (mx : Bool) (out : Vec n →ₗ[ℝ] Vec m) (act : Vec n) (w : ℝ) :
    scaled mx out act w = w • out act := by
  unfold scaled
  split
  · exact map_smul out w act
  · rfl

theorem scale_gradient (mx : Bool) (out : Vec n →ₗ[ℝ] Vec m) (act : Vec n)
    (w : ℝ) (g : Vec m) :
    HasDerivAt (fun z => pair g (scaled mx out act z)) (pair g (out act)) w := by
  have formula (z : ℝ) : pair g (scaled mx out act z) = z * pair g (out act) := by
    rw [weighting]
    simp [pair, Finset.mul_sum, mul_left_comm]
  simp_rw [formula]
  simpa using (hasDerivAt_id' w).mul_const (pair g (out act))

def incoming (dx : Bool) (extra : Option (Vec n)) :=
  if (reverse dx extra.isSome).head? = some "copy" then extra.getD 0 else (0 : Vec n)

theorem accumulated (dx : Bool) (extra : Option (Vec n))
    (route : Fin n → Option (Fin m)) (dw : Vec n) :
    scatter route (incoming dx extra + dw) = scatter route (extra.getD 0) + scatter route dw := by
  have eq : incoming dx extra = extra.getD 0 := by cases dx <;> cases extra <;> rfl
  rw [eq]
  funext i
  simp only [scatter, Pi.add_apply, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  split <;> simp

open MoE.Check
variable {k e p : Nat}

def write (mode : Mode) (existing update : Vec p) :=
  if (dest mode).target = "main" then (if (dest mode).add then existing else 0) + update
  else existing

theorem untouched (existing update : Vec p) :
    write .regular existing update = existing ∧ write .frozen existing update = existing :=
  ⟨rfl,rfl⟩

private theorem additions (xs : List (Vec p)) (existing : Vec p) :
    xs.foldl (write .accumulate) existing = existing + xs.sum := by
  induction xs generalizing existing with
  | nil => simp
  | cons g rest ih =>
    rw [List.foldl_cons, ih, List.sum_cons]
    exact add_assoc existing g rest.sum

theorem buffered (existing first : Vec p) (later : List (Vec p)) :
    later.foldl (write .accumulate) (write .overwrite existing first) = (first :: later).sum := by
  simp [additions, write, dest]

structure Batch (m n k e : Nat) where
  route : Route m n k e
  x : Vec m
  w : Vec k
  g : Vec m

def job (o : Ops m n k e) (a : Expert n p) (θ : Vec p) (b : Batch m n k e) :=
  (networkGrad o a b.route b.x b.w θ b.g).2

def sumLoss (o : Ops m n k e) (a : Expert n p) (θ v : Vec p)
    (xs : List (Batch m n k e)) (s : ℝ) :=
  (xs.map fun b => pair b.g (network o a b.route b.x b.w (line θ v s))).sum

private theorem total {o : Ops m n k e} (h : Contract o exactConversions)
    (a : Expert n p) (θ v : Vec p) (xs : List (Batch m n k e))
    (localGrad : ∀ b ∈ xs, Local a (gather b.route.tokens b.x) (gather b.route.weights b.w) θ) :
    HasDerivAt (sumLoss o a θ v xs) (pair (xs.map (job o a θ)).sum v) 0 := by
  induction xs with
  | nil =>
    have zero : pair (0 : Vec p) v = 0 := by simp [pair]
    rw [List.map_nil, List.sum_nil, zero]
    exact hasDerivAt_const _ _
  | cons b xs ih =>
    have first := network_derivative h a b.route b.x 0 b.w 0 θ v b.g (localGrad b (by simp))
    have same {u : Nat} (x : Vec u) (s : ℝ) : line x 0 s = x := by funext i; simp [line]
    have zero {u : Nat} (x : Vec u) : pair x 0 = 0 := by simp [pair]
    simp only [same,zero,zero_add] at first
    have split (u z : Vec p) : pair (u + z) v = pair u v + pair z v := by
      simp [pair, add_mul, Finset.sum_add_distrib]
    rw [List.map_cons, List.sum_cons, split]
    exact first.add (ih fun y hy => localGrad y (List.mem_cons_of_mem _ hy))

theorem main_gradient {o : Ops m n k e} (h : Contract o exactConversions)
    (a : Expert n p) (θ v existing : Vec p) (b : Batch m n k e) (xs : List (Batch m n k e))
    (localGrad : ∀ i ∈ b :: xs, Local a (gather i.route.tokens i.x) (gather i.route.weights i.w) θ) :
    let first := write .overwrite existing (job o a θ b)
    let final := (xs.map (job o a θ)).foldl (write .accumulate) first
    HasDerivAt (sumLoss o a θ v (b :: xs)) (pair final v) 0 := by
  dsimp only
  rw [buffered]
  exact total h a θ v _ localGrad

#print axioms untouched
#print axioms buffered
#print axioms main_gradient

#print axioms weighting
#print axioms scale_gradient
#print axioms accumulated
#print axioms storage
#print axioms weight
#print axioms schedule
#print axioms gradients
#print axioms scale_location

end MoE.Overlap
