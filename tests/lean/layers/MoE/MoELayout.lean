-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoELayout

namespace MoE.Layout

theorem agree (k : Kind) (t i w : Bool) :
    fake k t i w = real k t i w ↔
      (k = .i32 ∨ k = .i64) ∧ t ∧ i ∧ w := by
  cases k <;> cases t <;> cases i <;> cases w <;> decide

theorem gap (k : Kind) (t i w : Bool) :
    fake k t i w = true ∧ real k t i w = false ↔
      k = .fp32 ∨ t = false ∨ i = false ∨ w = false := by
  cases k <;> cases t <;> cases i <;> cases w <;> decide

theorem witness :
    fake .i32 true false true = true ∧
    real .i32 true false true = false ∧
    real .i32 true true true = true := by decide

#print axioms agree
#print axioms gap
#print axioms witness

end MoE.Layout
