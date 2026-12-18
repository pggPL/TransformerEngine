-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Elementwise
import ExtractedElementwiseParallel
import Mathlib.Logic.Equiv.Fin.Basic

namespace BiasPartition
open TEElementwise

theorem admission (n p : ℕ) (tp : Bool) :
    (construct n p tp).isSome = true ↔ tp = false ∨ p ∣ n := by
  cases tp <;> simp [construct, Nat.dvd_iff_mod_eq_zero]

theorem partitioned (p k : ℕ) (hp : 0 < p) :
    construct (p*k) p true = some (k, decide (1 < p)) := by
  simp [construct, Nat.mul_div_cancel_left _ hp]

def broadcast (x b : ℕ) := x = b ∨ x = 1 ∨ b = 1

theorem mismatch_iff (x b : ℕ) :
    broadcast x b ∧ real x b ≠ fake x b ↔ x = 1 ∧ b ≠ 1 := by
  simp [real, fake, broadcast]
  grind

theorem minimal : broadcast 1 2 ∧ real 1 2 = (2,2,2) ∧ fake 1 2 = (1,1,1) :=
  ⟨Or.inr (Or.inl rfl), rfl, rfl⟩

theorem documented (n : ℕ) :
    real n n = fake n n ∧ fake n n = (n,n,n) := by
  simp [real, fake]

variable {m p k : ℕ}

theorem derivative (hp : 0 < p) (x u dy : Fin (p*k) → Vec m) (b v : Vec (p*k))
    (reduce : BGrad m) (q : Fin p × Fin k → Vec m → Vec m) (quantize fp8 override : Bool)
    (kernel : ∀ j, let g := dy (finProdFinEquiv j)
                   reduce g (q j) = (∑ i, g i, q j g))
    (exactGrad : ∀ j, quantized quantize fp8 override →
       q j (dy (finProdFinEquiv j)) = dy (finProdFinEquiv j)) :
    construct (p*k) p true = some (k, decide (1 < p)) ∧
    HasDerivAt (fun t => ∑ a, ∑ i, dy a i * ((x a i + t * u a i) + (b a + t * v a)))
      (∑ j : Fin p × Fin k,
        let a := finProdFinEquiv j
        let result := bias reduce (q j) (x a) (dy a) (b a) quantize fp8 override
        (∑ i, result.2.1 i * u a i) + result.2.2 * v a) 0 := by
  refine ⟨partitioned p k hp, ?_⟩
  let f := fun t a => ∑ i, dy a i * ((x a i + t * u a i) + (b a + t * v a))
  have eq : (fun t => ∑ a, f t a) =
      fun t => ∑ j : Fin p × Fin k, f t (finProdFinEquiv j) := by
    funext t
    exact (Equiv.sum_comp finProdFinEquiv (f t)).symm
  rw [eq]
  apply HasDerivAt.fun_sum
  intro j hj
  let a := finProdFinEquiv j
  have one := bias_derivative reduce (q j) (x a) (dy a) (b a) quantize fp8 override
    (u a) (v a) (kernel j) (exactGrad j)
  simpa only [f, a, bias_correct reduce (q j) _ _ _ _ _ _ (kernel j)] using one

#print axioms admission
#print axioms partitioned
#print axioms mismatch_iff
#print axioms minimal
#print axioms documented
#print axioms derivative
end BiasPartition
