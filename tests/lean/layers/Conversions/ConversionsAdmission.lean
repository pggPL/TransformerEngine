-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Conversions
import ExtractedConversionsAdmission

namespace L2Public
open TEConversions

theorem warmup_restores (c : Constructor) (seed : Nat) :
    warmup seed c = ⟨if c.seq && c.batch && c.available && c.jit then 6 * 3 * 6 else 0, seed⟩ := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _⟩ <;> rfl

def ValidConfig (c : Call) :=
  !c.extra && !c.keyword && !(c.compile && !c.quantized && c.strided)

theorem admission (c : Call) :
    observed c = ⟨ValidConfig c, if ValidConfig c && c.enabled && c.inp then 2 else 0,
      ValidConfig c && c.enabled && c.inp⟩ := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

theorem valid_iff_python (c : Call) : ValidConfig c = true ↔ (observed c).ok = true := by
  rw [admission]

theorem matrix_derivative {m n : Nat} {k : Ops (Vec n) ℝ} (h : Arithmetic k)
    (c : Call) (ok : (observed c).backward = true)
    (decode : Vec n → Vec n) (x g u : Fin m → Vec n)
    (gradQ : Bool) {eps : ℝ} (he : 0 < eps) :
    let a : Flags := ⟨(observed c).backward, c.quantized, gradQ, false, false, false, false⟩
    HasDerivAt (fun t => ∑ i, dot (if gradQ then decode (g i) else g i)
        (normalize (shift (if c.quantized then decode (x i) else x i) (u i) t) eps))
      (∑ i, dot ((l2 k decode a (x i) (g i) eps).2.getD 0) (u i)) 0 := by
  intro a
  refine HasDerivAt.fun_sum fun i _ => ?_
  let dense : Flags := ⟨true, false, false, false, false, false, false⟩
  have d := l2_derivative h decode dense (if c.quantized then decode (x i) else x i) (u i)
    (if gradQ then decode (g i) else g i) he rfl rfl rfl
  simpa [l2_correct h, a, dense, ok] using d

#print axioms warmup_restores
#print axioms admission
#print axioms valid_iff_python
#print axioms matrix_derivative
end L2Public
