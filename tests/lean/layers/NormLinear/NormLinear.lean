-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinear

namespace NormLinear
open TELinear Joint

variable {m n k : ℕ} {u : Norm m k} {t : Tex n k}

def missingBias (c : Flags) := c.bias && c.trainB && !c.returnB && !c.dw

theorem values_correct (ht : TexContracts t) (hu : FusedContract u) (c : Flags)
    (a : Inputs m n k) (ok : missingBias c = false) :
    extracted u t c a = reference u c a := by
  unfold missingBias at ok
  unfold FusedContract at hu
  apply Result.ext <;>
    simp only [extracted, reference, pull, norm, chose, hu, ht.tn, ht.nn, ht.nt, ht.reduce,
      Option.getD_some, Option.getD_none, add_zero] <;> grind

theorem frozen_weight (c : Flags) (a : Inputs m n k) (h : missingBias c = true) :
    (extracted u t c a).bias = none ∧ (reference u c a).bias = some (db a.g) := by
  unfold missingBias at h
  simp only [extracted, reference, chose]
  grind

theorem correct_iff (ht : TexContracts t) (hu : FusedContract u) (c : Flags) (a : Inputs m n k) :
    extracted u t c a = reference u c a ↔ missingBias c = false := by
  refine ⟨fun h => ?_, values_correct ht hu c a⟩
  cases e : missingBias c
  · rfl
  · obtain ⟨left, right⟩ := frozen_weight (u := u) (t := t) c a e
    rw [h, right] at left
    contradiction

#print axioms values_correct
#print axioms frozen_weight
#print axioms correct_iff

private theorem pair_add (x y z : Mat m k) : pair (x + y) z = pair x z + pair y z := by
  simp [pair, add_mul, Finset.sum_add_distrib]

private theorem pair_forward (g : Mat m n) (x : Mat m k) (w : Mat n k) (b : Vec n) :
    pair g (forward x w b) = pair (dX g w) x + inner (db g) b := by
  simp only [pair, forward, mm, tr, dX, inner, db, mul_add, Finset.sum_add_distrib,
    Finset.mul_sum, Finset.sum_mul]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
    ring
  · rw [Finset.sum_comm]

private theorem pair_weight (g : Mat m n) (x : Mat m k) (w : Mat n k) :
    pair (dX g w) x = pair (dW g x) w := by
  simp only [pair, dX, dW, mm, tr, Finset.sum_mul]
  conv_lhs => arg 2; ext; rw [Finset.sum_comm]
  conv_rhs => arg 2; ext; rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
    Finset.sum_congr rfl fun l _ => ?_
  ring

private theorem pair_shift (a x y : Mat m n) (r : ℝ) :
    pair a (fun i j => x i j + r * y i j) = pair a x + r * pair a y := by
  simp only [pair, mul_add, Finset.sum_add_distrib, Finset.mul_sum, mul_left_comm r]

private theorem inner_shift (a x y : Vec n) (r : ℝ) :
    inner a (fun j => x j + r * y j) = inner a x + r * inner a y := by
  simp only [inner, mul_add, Finset.sum_add_distrib, Finset.mul_sum, mul_left_comm r]

private def normGrad (c : Flags) (a : Inputs m n k) :=
  dX a.g a.w + if c.returnNorm then a.gn else 0

private def extra (c : Flags) (a : Inputs m n k) := if c.returnInput then a.gx else 0

private def biasGrad (c : Flags) (a : Inputs m n k) : Vec n :=
  if c.bias then (if c.returnB then a.gb else db a.g) else 0

private theorem loss_eq (u : Norm m k) (c : Flags) (a : Inputs m n k) :
    loss a (reference u c a) = pair (normGrad c a) (norm u c a).y +
      pair (extra c a) a.x + inner (biasGrad c a) a.b := by
  simp only [loss, reference, normGrad, pair_forward, pair_add, extra, biasGrad, chose]
  cases h : c.bias <;> cases b : c.returnB <;> cases x : c.returnInput <;>
    cases z : c.returnNorm <;> simp [pair, inner] <;> ring

private theorem shifted_loss (u : Norm m k) (c : Flags) (a : Inputs m n k)
    (v : Direction m n k) (r : ℝ) :
    loss a (reference u c (shift a v r)) =
      (pair (normGrad c a) (norm u c (shift a v r)).y +
       r * pair (dX a.g v.w) (norm u c (shift a v r)).y) +
      ((pair (extra c a) a.x + inner (biasGrad c a) a.b) +
       r * (pair (extra c a) v.x + inner (biasGrad c a) v.b)) := by
  change loss (shift a v r) _ = _
  rw [loss_eq]
  simp only [normGrad, extra, biasGrad, shift, pair_add, pair_weight, pair_shift, inner_shift]
  ring

private theorem dot_eq (u : Norm m k) (c : Flags) (a : Inputs m n k) (v : Direction m n k)
    (hx : c.dx = false → v.x = 0) (hw : c.dw = false → v.w = 0)
    (hb : c.trainB = false → v.b = 0) :
    (reference u c a).dot v =
      (pull u c a (normGrad c a)).dot c v + pair (dW a.g (norm u c a).y) v.w +
      (pair (extra c a) v.x + inner (biasGrad c a) v.b) := by
  have x (p : Mat m k) : pair ((chose c.dx p).getD 0) v.x = pair p v.x := by
    cases h : c.dx
    · simp [hx h, pair]
    · rfl
  have w (p : Mat n k) : pair ((chose c.dw p).getD 0) v.w = pair p v.w := by
    cases h : c.dw
    · simp [hw h, pair]
    · rfl
  have b : inner ((reference u c a).bias.getD 0) v.b = inner (biasGrad c a) v.b := by
    cases h : c.trainB
    · simp [hb h, inner]
    · cases e : c.bias <;> simp [reference, chose, biasGrad, h, e]
  unfold Result.dot
  rw [b]
  simp only [reference, x, w, pair_add, Pull.dot, normGrad, extra]
  ring

theorem derivative (ht : TexContracts t) (hu : FusedContract u) (c : Flags) (a : Inputs m n k)
    (v : Direction m n k) (hn : NormContract u c a v) (ok : missingBias c = false)
    (hx : c.dx = false → v.x = 0) (hw : c.dw = false → v.w = 0)
    (hb : c.trainB = false → v.b = 0) :
    HasDerivAt (fun r => loss a (extracted u t c (shift a v r))) ((extracted u t c a).dot v) 0 := by
  simp only [fun i => values_correct ht hu c i ok, shifted_loss, dot_eq u c a v hx hw hb]
  have zero : shift a v 0 = a := by simp [shift]
  have dw := (hasDerivAt_id' (0 : ℝ)).fun_mul (hn (dX a.g v.w))
  simp only [one_mul, zero_mul, add_zero, zero] at dw
  rw [← pair_weight]
  have line (x y : ℝ) : HasDerivAt (fun r : ℝ => x + r * y) y 0 := by
    simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const y).const_add x)
  exact ((hn (normGrad c a)).fun_add dw).fun_add (line _ _)

#print axioms derivative
end NormLinear
