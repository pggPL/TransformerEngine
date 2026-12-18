-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedConversions
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

namespace TEConversions
noncomputable section

def quantized {V : Type} (c : Flags) (f b : V → V) (x g : V) :=
  (if c.fp8 && c.fwd && !c.inputQ then f x else x,
   if c.train then some (if c.fp8 && c.bwd && !c.hasOverride && !c.gradQ then b g else g) else none)

theorem quantize_correct {X V : Type} (c : Flags) (f b : X → X) (x g : X)
    (value : X → V) (qf qb : V → V)
    (hf : ∀ t, value (f t) = qf (value t)) (hb : ∀ t, value (b t) = qb (value t)) :
    let result := quantize c f b x g
    (value result.1, result.2.map value) = quantized c qf qb (value x) (value g) := by
  apply Prod.ext
  · cases e : c.fp8 <;> cases fwd : c.fwd <;> cases i : c.inputQ <;>
      simp [quantize, quantized, e, fwd, i, hf]
  · cases t : c.train <;> cases e : c.fp8 <;> cases bwd : c.bwd <;>
      cases o : c.hasOverride <;> cases i : c.gradQ <;> simp [quantize, quantized, t, e, bwd, o, i, hb]

abbrev Vec (n : ℕ) := Fin n → ℝ
variable {n : ℕ}

structure Arithmetic (k : Ops (Vec n) ℝ) : Prop where
  square : ∀ x, k.square x = fun j => x j * x j
  sum : ∀ x, k.sum x = ∑ j, x j
  add : ∀ a b, k.add a b = a + b
  rsqrt : ∀ a, k.rsqrt a = (Real.sqrt a)⁻¹
  mul : ∀ x y, k.mul x y = fun j => x j * y j
  scale : ∀ a x, k.scale a x = fun j => x j * a
  div : ∀ x a, k.div x a = fun j => x j / a
  sub : ∀ x y, k.sub x y = fun j => x j - y j

theorem arithmetic_consistent (n : ℕ) : ∃ k : Ops (Vec n) ℝ, Arithmetic k := by
  refine ⟨⟨fun x j => x j * x j, fun x => ∑ j, x j, (· + ·), fun a => (Real.sqrt a)⁻¹,
    fun x y j => x j * y j, fun a x j => x j * a, fun x a j => x j / a, fun x y j => x j - y j⟩, ?_⟩
  constructor <;> intros <;> rfl

def dot (x y : Vec n) := ∑ j, x j * y j

def normalize (x : Vec n) (eps : ℝ) : Vec n :=
  fun j => x j * (Real.sqrt (dot x x + eps))⁻¹

def gradient (x g : Vec n) (eps : ℝ) : Vec n :=
  let v := dot x x + eps
  fun j => (g j - x j * dot x g / v) * (Real.sqrt v)⁻¹

theorem l2_correct {k : Ops (Vec n) ℝ} (h : Arithmetic k) (d : Vec n → Vec n)
    (c : Flags) (x g : Vec n) (eps : ℝ) :
    l2 k d c x g eps =
      let u := if c.inputQ then d x else x
      let v := if c.gradQ then d g else g
      (normalize u eps, if c.train then some (gradient u v eps) else none) := by
  cases t : c.train <;> cases a : c.inputQ <;> cases b : c.gradQ <;>
    simp [l2, t, a, b, h.square, h.sum, h.add, h.rsqrt, h.mul, h.scale, h.div, h.sub,
      gradient, dot] <;> rfl

def shift (x u : Vec n) (t : ℝ) : Vec n := fun j => x j + t * u j

private theorem pair_normalized (x g : Vec n) (eps : ℝ) :
    dot g (normalize x eps) = dot x g * (Real.sqrt (dot x x + eps))⁻¹ := by
  simp only [dot, normalize, Finset.sum_mul]
  exact Finset.sum_congr rfl fun _ _ => by ring

private theorem pair_gradient (x u g : Vec n) (eps : ℝ) :
    dot (gradient x g eps) u =
      (dot u g - dot x u * dot x g / (dot x x + eps)) * (Real.sqrt (dot x x + eps))⁻¹ := by
  simp only [dot, gradient, Finset.sum_mul, div_eq_mul_inv, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

theorem l2_derivative {k : Ops (Vec n) ℝ} (h : Arithmetic k) (d : Vec n → Vec n)
    (c : Flags) (x u g : Vec n) {eps : ℝ} (he : 0 < eps) (ht : c.train = true)
    (hx : c.inputQ = false) (hg : c.gradQ = false) :
    HasDerivAt (fun t => dot g (l2 k d c (shift x u t) g eps).1)
      (dot ((l2 k d c x g eps).2.getD 0) u) 0 := by
  simp only [l2_correct h, ht, hx, hg, ↓reduceIte, Bool.false_eq_true, Option.getD_some,
    pair_normalized, pair_gradient]
  have h0 : shift x u 0 = x := by funext j; simp [shift]
  have hs : ∀ j, HasDerivAt (fun t => shift x u t j) (u j) 0 := by
    intro j
    simpa [shift] using (((hasDerivAt_id' (0 : ℝ)).mul_const (u j)).const_add (x j))
  have hn : HasDerivAt (fun t => dot (shift x u t) g) (dot u g) 0 :=
    HasDerivAt.fun_sum fun j _ => (hs j).mul_const (g j)
  have hv : HasDerivAt (fun t => dot (shift x u t) (shift x u t)) (2 * dot x u) 0 := by
    unfold dot
    rw [Finset.mul_sum]
    refine HasDerivAt.fun_sum fun j _ => ?_
    have hj := (hs j).fun_mul (hs j)
    rw [h0, mul_comm (u j), ← two_mul] at hj
    exact hj
  have pos : 0 < dot (shift x u 0) (shift x u 0) + eps :=
    add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun _ _ => mul_self_nonneg _) he
  have hr := ((hv.add_const eps).sqrt pos.ne').inv (Real.sqrt_pos.mpr pos).ne'
  convert hn.fun_mul hr using 1
  simp only [Pi.inv_apply, h0]
  rw [h0] at pos
  conv_lhs => arg 1; arg 2; arg 2; rw [← Real.sq_sqrt pos.le]
  ring

#print axioms quantize_correct
#print axioms arithmetic_consistent
#print axioms l2_correct
#print axioms l2_derivative

end
end TEConversions
