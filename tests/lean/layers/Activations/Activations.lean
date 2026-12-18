-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedActivations

namespace TEActivation

variable {X Y S : Type}

theorem plain_correct (n : Native X Y S) (p : Params) (q : Quant X Y)
    (x : X) (dy : Y) (k : Op) (cache blocks : Bool) :
    plain n p q x dy k cache blocks =
      let interleave := k.blocks && blocks
      let input := if interleave then n.unpack else id
      let saved := if cache then q.cache x else x
      let grad := if interleave then none else q.grad
      let dx := n.backward k.grad dy (input saved) grad (k.args p)
      (n.forward k.kernel (input x) q.out (k.args p), if interleave then n.pack dx else dx) := by
  cases k <;> cases cache <;> cases blocks <;> rfl

theorem scaled_correct (n : Native X Y S) (p : Params) (x : X) (dy : Y) (r : S)
    (k : Scaled) (train blocks : Bool) :
    scaled n p x dy r k train blocks =
      let op := k.base
      let size := if op.blocks && blocks then 2 else 0
      (n.scaled ("scaled_" ++ op.kernel) x r (op.args p) size,
       n.scaledGrad ("scaled_" ++ op.grad) dy x r (op.args p) size train) := by
  cases k <;> cases train <;> cases blocks <;> rfl

abbrev Vec (m : ℕ) := Fin m → ℝ
variable {m l : ℕ}

noncomputable def dot (g y : Vec m) := ∑ i, g i * y i
noncomputable def shift (x u : Vec m) (t : ℝ) : Vec m := fun i => x i + t * u i

def exactQuant : Quant X Y := ⟨none, none, id⟩

theorem plain_derivative (n : Native (Vec m) (Vec l) S) (p : Params)
    (k : Op) (blocks : Bool) (x u : Vec m) (dy : Vec l) (perm : Equiv.Perm (Fin m))
    (unpack : ∀ a i, n.unpack a i = a (perm i))
    (pack : ∀ a i, n.pack a i = a (perm.symm i))
    (kernel :
      let a := if k.blocks && blocks then n.unpack x else x
      let b := if k.blocks && blocks then n.unpack u else u
      HasDerivAt
      (fun t => dot dy (n.forward k.kernel (shift a b t) none (k.args p)))
      (dot (n.backward k.grad dy a none (k.args p)) b) 0) :
    HasDerivAt (fun t => dot dy (plain n p exactQuant (shift x u t) dy k false blocks).1)
      (dot (plain n p exactQuant x dy k false blocks).2 u) 0 := by
  have move (t : ℝ) : n.unpack (shift x u t) = shift (n.unpack x) (n.unpack u) t := by
    funext i
    simp [shift, unpack]
  have adjoint (z : Vec m) : dot (n.pack z) u = dot z (n.unpack u) := by
    unfold dot
    rw [← Equiv.sum_comp perm (fun i => n.pack z i * u i)]
    simp [pack, unpack]
  cases h : k.blocks && blocks
  · simpa [plain_correct, exactQuant, h] using kernel
  · simpa [plain_correct, exactQuant, h, move, adjoint] using kernel

theorem gate_value (σ : ℝ → ℝ) (x g dy : ℝ) :
    (gate σ x g dy).1 = x * (g * σ g) := rfl

theorem clamped_value (th : ℝ → ℝ) (s r : ℝ) (x dy : Vec m) (train : Bool) :
    (clamped th s r x dy train).1 = (fun i => (s * th (max (x i) 0 / s)) ^ 2 * r) ∧
    (clamped th s r x dy train).2.2.isSome = train := by
  cases train <;> exact ⟨rfl, rfl⟩

private theorem line (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const b).const_add a)

theorem scaled_derivative (n : Native (Vec m) (Vec l) ℝ) (p : Params)
    (k : Scaled) (train blocks : Bool) (x u : Vec m) (dy : Vec l)
    (r v : ℝ) (frozen : train = false → v = 0)
    (a : Vec m → Vec l) (b : Vec m)
    (kernel : HasDerivAt (fun t => dot dy (a (shift x u t))) (dot b u) 0)
    (fwd : ∀ z c, n.scaled ("scaled_" ++ k.base.kernel) z c (k.base.args p)
      (if k.base.blocks && blocks then 2 else 0) = fun i => a z i * c)
    (bwd : n.scaledGrad ("scaled_" ++ k.base.grad) dy x r (k.base.args p)
      (if k.base.blocks && blocks then 2 else 0) train =
        ((fun i => b i * r), if train then some (dot dy (a x)) else none)) :
    HasDerivAt (fun t => dot dy (scaled n p (shift x u t) dy (r + t * v) k train blocks).1)
      (dot (scaled n p x dy r k train blocks).2.1 u +
        (scaled n p x dy r k train blocks).2.2.getD 0 * v) 0 := by
  have h := kernel.fun_mul (line r v)
  have f (y : Vec l) (c : ℝ) : dot dy (fun i => y i * c) = dot dy y * c := by
    simp [dot, Finset.sum_mul, mul_assoc]
  have d : dot (fun i => b i * r) u = dot b u * r := by
    simp [dot, Finset.sum_mul, mul_right_comm]
  have start : shift x u 0 = x := by funext i; simp [shift]
  simp only [scaled_correct, fwd, bwd, f, d]
  cases train
  · simpa [frozen rfl] using h
  · simpa [start] using h

theorem gate_derivative (σ : ℝ → ℝ)
    (hs : ∀ a, HasDerivAt σ (σ a * (1 - σ a)) a) (x g dy u v : ℝ) :
    HasDerivAt (fun t : ℝ => dy * (gate σ (x + t * u) (g + t * v) dy).1)
      ((gate σ x g dy).2.1 * u + (gate σ x g dy).2.2 * v) 0 := by
  have ds := (hs (g + 0 * v)).comp 0 (line g v)
  have h := ((line x u).fun_mul ((line g v).fun_mul ds)).const_mul dy
  simp only [Function.comp_def, zero_mul, add_zero] at h
  apply h.congr_deriv
  unfold gate
  ring

private theorem squared_derivative (th : ℝ → ℝ) (hz : th 0 = 0)
    (ht : ∀ a, HasDerivAt th (1 - th a * th a) a) (s : ℝ) (hs : 0 < s) (x : ℝ) :
    HasDerivAt (fun a => (s * th (max a 0 / s)) ^ 2)
      (2 * (s * th (max x 0 / s)) * (1 - th (max x 0 / s) * th (max x 0 / s))) x := by
  have db := ((ht (x / s)).comp x ((hasDerivAt_id' x).div_const s)).const_mul s
  rw [mul_left_comm s _ (1 / s), one_div, mul_inv_cancel₀ hs.ne', mul_one] at db
  have raw : HasDerivAt (fun a => (s * th (a / s)) ^ 2)
      (2 * (s * th (x / s)) * (1 - th (x / s) * th (x / s))) x := by
    simp only [Function.comp_def] at db
    simp only [sq]
    exact (db.fun_mul db).congr_deriv (by ring)
  rcases lt_trichotomy x 0 with hx | rfl | hx
  · simp only [max_eq_right hx.le, zero_div, hz, mul_zero, zero_mul]
    apply (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds hx] with y hy
    simp [max_eq_right (le_of_lt hy), hz]
  · simp only [max_self, zero_div, hz, mul_zero, zero_mul] at raw ⊢
    rw [← hasDerivWithinAt_univ, ← Set.Iic_union_Ici (a := (0 : ℝ))]
    apply HasDerivWithinAt.union
    · apply (hasDerivAt_const (0 : ℝ) (0 : ℝ)).hasDerivWithinAt.congr_of_mem _ Set.self_mem_Iic
      intro y hy
      simp [max_eq_right (Set.mem_Iic.mp hy), hz]
    · apply raw.hasDerivWithinAt.congr_of_mem _ Set.self_mem_Ici
      intro y hy
      rw [max_eq_left (Set.mem_Ici.mp hy)]
  · rw [max_eq_left hx.le]
    apply raw.congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds hx] with y hy
    rw [max_eq_left (le_of_lt hy)]

theorem clamped_derivative (th : ℝ → ℝ) (hz : th 0 = 0)
    (ht : ∀ a, HasDerivAt th (1 - th a * th a) a) (s : ℝ) (hs : 0 < s) (r v : ℝ)
    (x dy u : Fin m → ℝ) (train : Bool) (frozen : train = false → v = 0) :
    HasDerivAt (fun t : ℝ => ∑ i, dy i *
      (clamped th s (r + t * v) (fun j => x j + t * u j) dy train).1 i)
      ((∑ i, (clamped th s r x dy train).2.1 i * u i) +
        (clamped th s r x dy train).2.2.getD 0 * v) 0 := by
  let a := fun i => th (max (x i) 0 / s)
  have row : HasDerivAt (fun t : ℝ => ∑ i,
      dy i * ((s * th (max (x i + t * u i) 0 / s)) ^ 2 * (r + t * v)))
      (∑ i, ((dy i * r * (2 * (s * a i) * (1 - a i * a i))) * u i +
        (s * a i) ^ 2 * dy i * v)) 0 := by
    refine HasDerivAt.fun_sum fun i _ => ?_
    have h := (squared_derivative th hz ht s hs (x i + 0 * u i)).comp 0 (line (x i) (u i))
    have d := (h.fun_mul (line r v)).const_mul (dy i)
    simp only [Function.comp_def, zero_mul, add_zero] at d
    apply d.congr_deriv
    unfold a
    ring
  cases train
  · simpa [clamped, frozen rfl, a] using row
  · simpa only [clamped, a, Option.getD_some, Finset.sum_mul, Finset.sum_add_distrib] using row

#print axioms clamped_derivative
#print axioms clamped_value
#print axioms gate_value
#print axioms plain_derivative
#print axioms scaled_derivative
#print axioms plain_correct
#print axioms scaled_correct
#print axioms gate_derivative

end TEActivation
