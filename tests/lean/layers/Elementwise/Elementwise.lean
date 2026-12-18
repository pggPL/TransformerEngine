-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedElementwise

namespace TEElementwise

private theorem line (a b : ℝ) : HasDerivAt (fun t : ℝ => a + t * b) b 0 := by
  simpa using (((hasDerivAt_id' (0 : ℝ)).mul_const b).const_add a)

theorem vector_correct (x dy b : ℝ) : vector x dy b = (x + b, dy, dy) := rfl

theorem vector_derivative (x dy b u v : ℝ) :
    HasDerivAt (fun t => dy * (vector (x + t * u) dy (b + t * v)).1)
      ((vector x dy b).2.1 * u + (vector x dy b).2.2 * v) 0 := by
  simpa [vector, mul_add] using ((line x u).fun_add (line b v)).const_mul dy

variable {m : ℕ} (reduce : BGrad m) (q : Vec m → Vec m) (x dy : Vec m) (b : ℝ)
  (quantize fp8 override : Bool)

def quantized (quantize fp8 override : Bool) := quantize && !(fp8 && override)

theorem bias_correct
    (kernel : reduce dy q = (∑ i, dy i, q dy)) :
    bias reduce q x dy b quantize fp8 override =
      ((fun i => x i + b), if quantized quantize fp8 override then q dy else dy, ∑ i, dy i) := by
  cases quantize <;> cases fp8 <;> cases override <;> simp [bias, quantized, kernel]

theorem bias_derivative (u : Vec m) (v : ℝ)
    (kernel : reduce dy q = (∑ i, dy i, q dy))
    (exactGrad : quantized quantize fp8 override → q dy = dy) :
    HasDerivAt (fun t => ∑ i, dy i *
      (bias reduce q (fun j => x j + t * u j) dy (b + t * v) quantize fp8 override).1 i)
      ((∑ i, (bias reduce q x dy b quantize fp8 override).2.1 i * u i) +
        (bias reduce q x dy b quantize fp8 override).2.2 * v) 0 := by
  have grad : (if quantized quantize fp8 override then q dy else dy) = dy := by
    split
    · exact exactGrad ‹_›
    · rfl
  simp only [bias_correct reduce q _ dy _ quantize fp8 override kernel, grad, Finset.sum_mul,
    ← Finset.sum_add_distrib, ← mul_add]
  exact HasDerivAt.fun_sum fun i _ => ((line (x i) (u i)).fun_add (line b v)).const_mul (dy i)

theorem scale_correct (x dy s : ℝ) : scale x dy s = (x * s, dy * s) := rfl

theorem scale_derivative (x dy s u : ℝ) :
    HasDerivAt (fun t => dy * (scale (x + t * u) dy s).1) ((scale x dy s).2 * u) 0 := by
  apply (((line x u).mul_const s).const_mul dy).congr_deriv
  unfold scale
  ring

variable {M : Type} (fwd : ℝ → ℝ → ℝ × M) (bwd : ℝ → M → ℝ → ℝ) (draw : ℝ → ℝ)
  (p : ℝ) (train low aligned : Bool)

noncomputable def gain (draw : ℝ → ℝ) (p : ℝ) := draw (1 - p) * (1 / (1 - p))

theorem dropout_dispatch (x dy : ℝ) :
    dropout fwd bwd draw x dy p train low aligned =
      if train then
        if low && aligned then ((fwd x p).1, bwd dy (fwd x p).2 p)
        else (x * gain draw p, dy * gain draw p)
      else (x, dy) := by
  cases train <;> cases low <;> cases aligned <;> rfl

structure DropoutContract : Prop where
  forward : ∀ a, (fwd a p).1 = a * gain draw p
  backward : ∀ a g, bwd g (fwd a p).2 p = g * gain draw p

theorem dropout_correct (kernel : DropoutContract fwd bwd draw p) (x dy : ℝ) :
    dropout fwd bwd draw x dy p train low aligned =
      scale x dy (if train then gain draw p else 1) := by
  cases train <;> simp [dropout_dispatch, kernel.forward, kernel.backward, scale_correct]

theorem dropout_derivative (kernel : DropoutContract fwd bwd draw p) (x dy u : ℝ) :
    HasDerivAt (fun t => dy *
      (dropout fwd bwd draw (x + t * u) dy p train low aligned).1)
      ((dropout fwd bwd draw x dy p train low aligned).2 * u) 0 := by
  simp only [dropout_correct fwd bwd draw p train low aligned kernel]
  apply scale_derivative

theorem unfused_mean (hp : 0 ≤ p ∧ p < 1) (x dy : ℝ) :
    let dropped := dropout fwd bwd (fun _ => 0) x dy p true false aligned
    let kept := dropout fwd bwd (fun _ => 1) x dy p true false aligned
    (p * dropped.1 + (1 - p) * kept.1, p * dropped.2 + (1 - p) * kept.2) = (x, dy) := by
  have avg (z : ℝ) :
      p * (z * gain (fun _ => 0) p) + (1 - p) * (z * gain (fun _ => 1) p) = z := by
    simp [gain, mul_left_comm (1 - p) z, mul_inv_cancel₀ (sub_pos.mpr hp.2).ne']
  simp [dropout_dispatch, avg]

#print axioms unfused_mean
#print axioms vector_correct
#print axioms vector_derivative
#print axioms bias_correct
#print axioms bias_derivative
#print axioms scale_correct
#print axioms scale_derivative
#print axioms dropout_dispatch
#print axioms dropout_correct
#print axioms dropout_derivative

end TEElementwise
