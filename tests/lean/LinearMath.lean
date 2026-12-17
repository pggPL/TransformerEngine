-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Policy
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

namespace TELinear

abbrev Mat (m n : ℕ) := Fin m → Fin n → ℝ
variable {m n k : ℕ}

def mm (a : Mat m k) (b : Mat k n) : Mat m n :=
  fun i j => ∑ l, a i l * b l j

def tr (a : Mat m n) : Mat n m := fun j i => a i j

def forward (x : Mat m k) (w : Mat n k) (b : Fin n → ℝ) : Mat m n :=
  fun i j => mm x (tr w) i j + b j

def dX (g : Mat m n) (w : Mat n k) : Mat m k := mm g w

def dW (g : Mat m n) (x : Mat m k) : Mat n k := mm (tr g) x

def db (g : Mat m n) (j : Fin n) : ℝ := ∑ i, g i j

def pair (g y : Mat m n) : ℝ := ∑ i, ∑ j, g i j * y i j

theorem forward_exact (x : Mat m k) (w : Mat n k) (b : Fin n → ℝ) (i : Fin m) (j : Fin n) :
    forward x w b i j = (∑ l, x i l * w j l) + b j := rfl

private theorem leftAdjoint (g : Mat m n) (w : Mat n k) (u : Mat m k) :
    pair g (mm u (tr w)) = pair (dX g w) u := by
  simp only [pair, mm, tr, dX, Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun j _ => ?_
  ring

private theorem rightAdjoint (g : Mat m n) (x : Mat m k) (v : Mat n k) :
    pair g (mm x (tr v)) = pair (dW g x) v := by
  simp only [pair, mm, tr, dW, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun i _ => ?_
  ring

private theorem biasAdjoint (g : Mat m n) (c : Fin n → ℝ) :
    pair g (fun _ j => c j) = ∑ j, db g j * c j := by
  simp only [pair, db, Finset.sum_mul]
  rw [Finset.sum_comm]

private theorem line (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const b).const_add a)

theorem backward_exact (x u : Mat m k) (w v : Mat n k) (b c : Fin n → ℝ) (g : Mat m n) :
    HasDerivAt (fun t : ℝ => pair g
        (forward (fun i l => x i l + t * u i l)
                 (fun j l => w j l + t * v j l) (fun j => b j + t * c j)))
      (pair (dX g w) u + pair (dW g x) v + ∑ j, db g j * c j) 0 := by
  rw [← leftAdjoint, ← rightAdjoint, ← biasAdjoint]
  simp only [pair, ← Finset.sum_add_distrib, ← mul_add]
  refine HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => ?_
  refine HasDerivAt.const_mul _ ?_
  simp only [forward, mm, tr, ← Finset.sum_add_distrib]
  refine HasDerivAt.fun_add ?_ (line _ _)
  refine HasDerivAt.fun_sum fun l _ => ?_
  simpa using (line (x i l) (u i l)).fun_mul (line (w j l) (v j l))


end TELinear

namespace LinearState

open TELinear

variable {m n k : ℕ}

private theorem along (a v : ℝ) :
    HasDerivAt (fun t : ℝ => a + t * v) v 0 := by
  simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const v).const_add a)

def objective (c : B) (retX : Bool) (g : Mat m n) (r : Mat m k) (h : Fin n → ℝ)
    (x : Mat m k) (w : Mat n k) (b : Fin n → ℝ) : ℝ :=
  pair g (forward x w (fun j => if c.internal || c.post then b j else 0)) +
  pair (fun i l => if retX then r i l else 0) x +
  ∑ j, (if c.bias && c.returnB then h j else 0) * b j

theorem public_gradients (c : B) (retX : Bool) (x u : Mat m k) (w v : Mat n k)
    (b z : Fin n → ℝ) (g : Mat m n) (r : Mat m k) (h : Fin n → ℝ) :
    HasDerivAt (fun t : ℝ => objective c retX g r h
       (fun i l => x i l + t * u i l) (fun j l => w j l + t * v j l)
       (fun j => b j + t * z j))
      (pair (fun i l => dX g w i l + (if retX then r i l else 0)) u +
       pair (dW g x) v +
       ∑ j, (if c.bias then (if c.returnB then h j else db g j) else 0) * z j) 0 := by
  let R : Mat m k := fun i l => if retX then r i l else 0
  let H := fun j => if c.bias && c.returnB then h j else 0
  let mask := fun (a : Fin n → ℝ) j => if c.internal || c.post then a j else 0
  have hr : HasDerivAt (fun t : ℝ => pair R (fun i l => x i l + t * u i l))
      (pair R u) 0 := by
    unfold pair
    refine HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun l _ => ?_
    exact (along _ _).const_mul _
  have hb : HasDerivAt (fun t : ℝ => ∑ j, H j * (b j + t * z j)) (∑ j, H j * z j) 0 := by
    refine HasDerivAt.fun_sum fun j _ => ?_
    exact (along _ _).const_mul _
  have main := ((backward_exact x u w v (mask b) (mask z) g).fun_add hr).fun_add hb
  have hx : pair (fun i l => dX g w i l + (if retX then r i l else 0)) u =
      pair (dX g w) u + pair R u := by simp only [pair, R, add_mul, Finset.sum_add_distrib]
  have hz : (∑ j, (if c.bias then (if c.returnB then h j else db g j) else 0) * z j) =
      (∑ j, db g j * mask z j) + ∑ j, H j * z j := by
    cases b1 : c.bias <;> cases b2 : c.returnB <;>
      simp [mask, H, (B.routing c).1, b1, b2]
  rw [hx, hz, show pair (dX g w) u + pair R u + pair (dW g x) v +
      ((∑ j, db g j * mask z j) + ∑ j, H j * z j) =
      pair (dX g w) u + pair (dW g x) v + (∑ j, db g j * mask z j) +
      pair R u + ∑ j, H j * z j by ring]
  unfold objective
  cases flag : (c.internal || c.post) <;> simpa [R, H, mask, flag] using main


#print axioms public_gradients
end LinearState
