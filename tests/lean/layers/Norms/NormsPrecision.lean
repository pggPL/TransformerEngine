-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormsPrecision

namespace NormPrecision

def target (w : Scalar) : AMP → Scalar
  | .off => w
  | .bf16 => .bf16
  | .fp16 => .fp16

theorem computation (w : Scalar) (mode : AMP) :
    let t := target w mode
    computed w mode = ⟨t,t,t,t,t⟩ := by cases w <;> cases mode <;> rfl

theorem alias_iff (inp out : Scalar) (quantized strided : Bool) :
    sharesInput inp out quantized strided = true ↔
      inp = out ∧ quantized = false ∧ strided = false := by
  cases inp <;> cases out <;> cases quantized <;> cases strided <;> decide

theorem release (inp w : Scalar) (mode : AMP) (quantized strided compiling : Bool) :
    let shared := sharesInput inp (computed w mode).out quantized strided
    released compiling shared = true ↔
      compiling = false ∧ (inp ≠ target w mode ∨ quantized = true ∨ strided = true) := by
  rw [computation]
  generalize target w mode = out
  cases inp <;> cases out <;> cases quantized <;> cases strided <;> cases compiling <;> decide

#print axioms computation
#print axioms alias_iff
#print axioms release
end NormPrecision
