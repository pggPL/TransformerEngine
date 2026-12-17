-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Minibatch

namespace Joint
open TELinear LinearState

variable {n k : ℕ} {t : Tex n k}
variable {s last : Runtime n k} {xs : List (Request n k)} {ys : List (Reply n k)}

def Request.raw (t : Tex n k) (q : Request n k) := t.nt q.a.x q.a.g

def roundAdd (t : Tex n k) (a : Mat n k) (p : Request n k) :=
  t.adds.fusedAdd a (p.raw t)

def stepW (t : Tex n k) (b : Buffers (Mat n k)) (q : Request n k) :=
  idealWeight q.a.cfg t.adds (q.raw t) b

theorem raw_weights (run : Run t s xs ys last) :
    (observe last).grads.w = xs.foldl (stepW t) (observe s).grads.w := by
  induction run with
  | done => rfl
  | call a v _ ih =>
    rw [ih, List.foldl_cons]
    simp only [observe, execute, updates_correct v.safe _ _ _ _ v.order, logicalUpdates,
      Request.raw, stepW]
  | backward_dw h _ ih =>
    rw [ih]
    simp only [observe, (pop_correct _ _ h).1]

theorem raw_tail (t : Tex n k) (b : Buffers (Mat n k)) (xs : List (Request n k))
    (adds : ∀ p ∈ xs, p.fused false) :
    (xs.foldl (stepW t) b).main = xs.foldl (roundAdd t) b.main := by
  induction xs generalizing b with
  | nil => rfl
  | cons p xs ih =>
    obtain ⟨dw, f, r⟩ := adds p (by simp)
    rw [List.foldl_cons, List.foldl_cons, ih _ (fun u h => adds u (List.mem_cons_of_mem p h))]
    simp [stepW, idealWeight, spec, dw, f, r, roundAdd]

theorem rounded_buffer {q : Request n k} (run : Run t s (q :: xs) ys last)
    (done : last.p.fifo = []) (reset : q.fused true) (adds : ∀ p ∈ xs, p.fused false) :
    last.p.grads.w.main = xs.foldl (roundAdd t) (q.raw t) := by
  have hw := congrArg Buffers.main (raw_weights run)
  obtain ⟨dw, f, r⟩ := reset
  rw [List.foldl_cons, raw_tail _ _ _ adds] at hw
  simpa [observe, drain, done, stepW, idealWeight, spec, dw, f, r] using hw

variable (i : Fin n) (j : Fin k)

def Within (t : Tex n k) (err : Request n k → ℝ) :
    Mat n k → List (Request n k) → Prop
  | _, [] => True
  | a, p :: ps =>
    |roundAdd t a p i j - (a i j + p.delta i j)| ≤ err p ∧
    Within t err (roundAdd t a p) ps

theorem tail_error (t : Tex n k) (err : Request n k → ℝ)
    (a target : Mat n k) (xs : List (Request n k)) (h : Within i j t err a xs) :
    |(xs.foldl (roundAdd t) a) i j - (target + (xs.map Request.delta).sum) i j| ≤
      |a i j - target i j| + (xs.map err).sum := by
  induction xs generalizing a target with
  | nil => simp
  | cons p rest ih =>
    rw [Within] at h
    have hh := ih (roundAdd t a p) (target + p.delta) h.2
    have step : |roundAdd t a p i j - (target + p.delta) i j| ≤
        |a i j - target i j| + err p := by
      refine (abs_sub_le _ (a i j + p.delta i j) _).trans ?_
      simp only [Pi.add_apply, add_sub_add_right_eq_sub]
      rw [add_comm |a i j - target i j|]
      exact add_le_add h.1 le_rfl
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ← add_assoc]
    exact hh.trans (add_le_add step le_rfl)

theorem main_grad_error {q : Request n k} (run : Run t s (q :: xs) ys last)
    (done : last.p.fifo = []) (reset : q.fused true) (adds : ∀ p ∈ xs, p.fused false)
    (err : Request n k → ℝ) (base : |q.raw t i j - q.delta i j| ≤ err q)
    (steps : Within i j t err (q.raw t) xs) :
    |last.p.grads.w.main i j - ((q :: xs).map Request.delta).sum i j| ≤
      ((q :: xs).map err).sum := by
  rw [rounded_buffer run done reset adds]
  simp only [List.map_cons, List.sum_cons]
  exact (tail_error i j t err _ q.delta xs steps).trans (add_le_add base le_rfl)

#print axioms raw_weights
#print axioms rounded_buffer
#print axioms main_grad_error
end Joint
