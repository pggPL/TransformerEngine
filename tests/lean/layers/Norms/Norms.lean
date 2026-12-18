-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNorms
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

namespace TENorm
noncomputable section

abbrev Vec (n : ℕ) := Fin n → ℝ
abbrev Mat (m n : ℕ) := Fin m → Vec n
abbrev Native (m n : ℕ) := Kernels (Mat m n) (Vec n) (Vec m) ℝ

variable {m n : ℕ}

def dot (u v : Vec n) := ∑ j, u j * v j

def offset (layer : Bool) (x : Vec n) : ℝ :=
  if layer then (∑ j, x j) / n else 0

def centered (layer : Bool) (x : Vec n) : Vec n := fun j => x j - offset layer x

def invStd (layer : Bool) (x : Mat m n) (eps : ℝ) : Vec m :=
  fun i => (Real.sqrt (dot (centered layer (x i)) (centered layer (x i)) / n + eps))⁻¹

def normalized (layer : Bool) (x : Mat m n) (eps : ℝ) : Mat m n :=
  fun i j => centered layer (x i) j * invStd layer x eps i

def scale (zero : Bool) (w : Vec n) : Vec n := fun j => w j + if zero then 1 else 0

def output (layer zero : Bool) (z : Mat m n) (w b : Vec n) : Mat m n :=
  fun i j => z i j * scale zero w j + if layer then b j else 0

def project (layer : Bool) (r : ℝ) (z u : Vec n) : Vec n :=
  fun j => r * (centered layer u j - z j * (dot z u / n))

def dx (layer zero : Bool) (r : Vec m) (z dy : Mat m n) (w : Vec n) : Mat m n :=
  fun i => project layer (r i) (z i) (fun j => dy i j * scale zero w j)

def dw (z dy : Mat m n) : Vec n := fun j => ∑ i, dy i j * z i j
def db (dy : Mat m n) : Vec n := fun j => ∑ i, dy i j

structure Contracts (k : Native m n) : Prop where
  layerF : ∀ x w b eps zero, 0 < eps →
    k.LayerNormFwd x w b eps zero =
      (output true zero (normalized true x eps) w b, fun i => offset true (x i), invStd true x eps)
  rmsF : ∀ x w eps zero, 0 < eps →
    k.RMSNormFwd x w eps zero =
      (output false zero (normalized false x eps) w 0, (), invStd false x eps)
  layerB : ∀ g x w eps zero, 0 < eps →
    k.LayerNormBwd g x (fun i => offset true (x i)) (invStd true x eps) w zero =
      (dx true zero (invStd true x eps) (normalized true x eps) g w,
       dw (normalized true x eps) g, db g)
  rmsB : ∀ g x w eps zero, 0 < eps →
    k.RMSNormBwd g x (invStd false x eps) w zero =
      (dx false zero (invStd false x eps) (normalized false x eps) g w,
       dw (normalized false x eps) g)

def ideal : Native m n where
  LayerNormFwd x w b eps zero :=
    (output true zero (normalized true x eps) w b, fun i => offset true (x i), invStd true x eps)
  RMSNormFwd x w eps zero :=
    (output false zero (normalized false x eps) w 0, (), invStd false x eps)
  LayerNormBwd g x μ r w zero :=
    let z := fun i j => (x i j - μ i) * r i
    (dx true zero r z g w, dw z g, db g)
  RMSNormBwd g x r w zero :=
    let z := fun i j => centered false (x i) j * r i
    (dx false zero r z g w, dw z g)

theorem contracts_consistent : Contracts (ideal : Native m n) := by
  constructor <;> intros <;> rfl

def reference (layer train zero : Bool) (x g : Mat m n) (w b : Vec n) (eps : ℝ) :=
  let z := normalized layer x eps
  (output layer zero z w b, if train then
    some (dx layer zero (invStd layer x eps) z g w, dw z g, if layer then some (db g) else none)
    else none)

theorem norms_correct {k : Native m n} (h : Contracts k) (layer train zero : Bool)
    (x g : Mat m n) (w b : Vec n) {eps : ℝ} (he : 0 < eps) :
    extracted k layer train zero x g w b eps = reference layer train zero x g w b eps := by
  cases layer <;> cases train <;>
    simp [extracted, reference, h.layerF, h.rmsF, h.layerB, h.rmsB, he] <;> rfl

def shift (x u : Vec n) (t : ℝ) : Vec n := fun j => x j + t * u j

def move (x u : Mat m n) (t : ℝ) : Mat m n := fun i => shift (x i) (u i) t

private theorem shift_deriv (x u : Vec n) (j : Fin n) :
    HasDerivAt (fun t => shift x u t j) (u j) 0 := by
  simpa [shift] using (((hasDerivAt_id' (0 : ℝ)).mul_const (u j)).const_add (x j))

private theorem center_deriv (l : Bool) (x u : Vec n) (j : Fin n) :
    HasDerivAt (fun t => centered l (shift x u t) j) (centered l u j) 0 := by
  refine (shift_deriv x u j).fun_sub ?_
  cases l
  · exact hasDerivAt_const _ _
  · refine HasDerivAt.div_const ?_ (n : ℝ)
    exact HasDerivAt.fun_sum fun k _ => shift_deriv x u k

private theorem centered_dot (l : Bool) (x u : Vec n) :
    dot (centered l x) (centered l u) = dot (centered l x) u := by
  cases l
  · simp [dot, centered, offset]
  · by_cases hn : n = 0
    · subst n
      simp [dot]
    have h : (∑ j, centered true x j) = 0 := by
      have hne : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
      simp [centered, offset, Finset.sum_sub_distrib, mul_div_cancel₀ _ hne]
    simp only [dot, show ∀ j, centered true u j = u j - offset true u from fun _ => rfl, mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, h, zero_mul, sub_zero]

private theorem norm_deriv (l : Bool) (x u : Mat m n) {eps : ℝ} (he : 0 < eps)
    (i : Fin m) (j : Fin n) :
    HasDerivAt (fun t => normalized l (move x u t) eps i j)
      (project l (invStd l x eps i) (normalized l x eps i) (u i) j) 0 := by
  let c := centered l (x i)
  let d := centered l (u i)
  let v := fun t => centered l (move x u t i)
  have hs : shift (x i) (u i) 0 = x i := by funext k; simp [shift]
  have hc : v 0 = c := by simp [v, c, move, hs]
  have hv : HasDerivAt (fun t => dot (v t) (v t)) (2 * dot c d) 0 := by
    have h : ∀ k, HasDerivAt (fun t => v t k) (d k) 0 :=
      fun k => center_deriv l (x i) (u i) k
    unfold dot
    rw [Finset.mul_sum]
    refine HasDerivAt.fun_sum fun k _ => ?_
    have hk := (h k).fun_mul (h k)
    rw [hc, mul_comm (d k), ← two_mul] at hk
    exact hk
  have pos : 0 < dot (v 0) (v 0) / n + eps :=
    add_pos_of_nonneg_of_pos (div_nonneg (Finset.sum_nonneg fun _ _ => mul_self_nonneg _)
      (Nat.cast_nonneg _)) he
  have hr := (((hv.div_const n).add_const eps).sqrt pos.ne').inv (Real.sqrt_pos.mpr pos).ne'
  have hz := (center_deriv l (x i) (u i) j).fun_mul hr
  rw [hc, hs] at hz
  have hd : dot (normalized l x eps i) (u i) = dot c d * invStd l x eps i := by
    unfold c d
    rw [centered_dot]
    simp only [dot, normalized, Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => mul_right_comm _ _ _
  unfold project
  rw [hd]
  convert hz using 1
  · rfl
  simp only [normalized, invStd, c, d, Pi.inv_apply, hc]
  ring

private theorem dot_comm (u v : Vec n) : dot u v = dot v u :=
  Finset.sum_congr rfl fun _ _ => mul_comm _ _

private theorem dot_project (l : Bool) (r : ℝ) (z u v : Vec n) :
    dot u (project l r z v) =
      r * (dot u v - (∑ j, u j) * offset l v - dot z u * (dot z v / n)) := by
  simp only [dot, project, centered, Finset.sum_mul, ← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => by ring

private theorem adjoint (l : Bool) (r : ℝ) (z u v : Vec n) :
    dot u (project l r z v) = dot (project l r z u) v := by
  rw [dot_comm _ v, dot_project, dot_project, dot_comm u v]
  unfold offset
  split <;> ring

def pair (x y : Mat m n) := ∑ i, dot (x i) (y i)

private theorem tangent (l zero : Bool) (x u g : Mat m n) (w b v c : Vec n)
    {eps : ℝ} (he : 0 < eps) :
    HasDerivAt (fun t => pair g (output l zero (normalized l (move x u t) eps)
        (shift w v t) (shift b c t)))
      (pair (dx l zero (invStd l x eps) (normalized l x eps) g w) u +
       dot (dw (normalized l x eps) g) v + dot (db g) (if l then c else 0)) 0 := by
  have hp : pair (dx l zero (invStd l x eps) (normalized l x eps) g w) u =
      ∑ i, dot (fun j => g i j * scale zero w j)
        (project l (invStd l x eps i) (normalized l x eps i) (u i)) :=
    Finset.sum_congr rfl fun _ _ => (adjoint _ _ _ _ _).symm
  rw [hp]
  simp only [pair, dot, dw, db, Finset.sum_mul]
  rw [Finset.sum_comm (f := fun j i => g i j * normalized l x eps i j * v j),
      Finset.sum_comm (f := fun j i => g i j * (if l then c else 0) j)]
  simp only [← Finset.sum_add_distrib]
  refine HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => ?_
  have hw : HasDerivAt (fun t => scale zero (shift w v t) j) (v j) 0 :=
    (shift_deriv w v j).add_const _
  have hb : HasDerivAt (fun t => if l then shift b c t j else 0) ((if l then c else 0) j) 0 := by
    cases l
    · exact hasDerivAt_const _ _
    · exact shift_deriv b c j
  have h := (((norm_deriv l x u he i j).fun_mul hw).fun_add hb).const_mul (g i j)
  have h0 : move x u 0 = x := by funext a d; simp [move, shift]
  have hw0 : shift w v 0 = w := by funext d; simp [shift]
  rw [h0, hw0] at h
  convert h using 1
  · rfl
  ring

theorem norms_derivative {k : Native m n} (h : Contracts k) (l zero : Bool)
    (x u g : Mat m n) (w b v c : Vec n) {eps : ℝ} (he : 0 < eps) :
    HasDerivAt (fun t => pair g (extracted k l true zero (move x u t) g
      (shift w v t) (shift b c t) eps).1)
      (let grad := (extracted k l true zero x g w b eps).2.getD (0, 0, none)
       pair grad.1 u + dot grad.2.1 v + dot (grad.2.2.getD 0) c) 0 := by
  simp only [norms_correct h _ _ _ _ _ _ _ he, reference, ↓reduceIte, Option.getD_some]
  have ht := tangent l zero x u g w b v c he
  cases l <;> simpa [dot] using ht

#print axioms contracts_consistent
#print axioms norms_correct
#print axioms norms_derivative

end
end TENorm
