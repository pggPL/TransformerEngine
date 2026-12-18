-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearSharding

namespace NormLinearFSDP
open NormLinearChecked NormLinear TELinear NormMeta

theorem lifespan (c : Request) :
    order c = if c.fp8 then [.quantize, .quantize, .dgrad, .clear] else [.dgrad] := by
  unfold order
  grind

theorem input_gradient_weight {m n k : ℕ} (c : Request) (q : Quant m n k) (a : Inputs m n k) :
    operand c q a =
      if failure c then none
      else if c.fp8 && !(c.override && !c.dequant) then some (q.weight a.w)
      else some a.w := by
  unfold operand failure
  grind

set_option maxHeartbeats 1500000 in
theorem fake_result (c : Request) (d : Dims) : fake c d = expected c d := by
  cases h : c.w32 <;>
    simp [fake, expected, metadata, profile, h, bf, fp] <;> grind

set_option maxHeartbeats 1500000 in
theorem real_result (c : Request) (d : Dims) :
    impl c d = if failure c then {expected c d with gradients := none} else expected c d := by
  cases h : c.w32 <;> cases f : c.fp8 <;>
    simp [impl, expected, metadata, profile, failure, h, f, bf, fp] <;> grind

theorem agree_iff (c : Request) (d : Dims) : impl c d = fake c d ↔ failure c = false := by
  rw [real_result, fake_result]
  cases h : failure c <;> simp [expected]

#print axioms lifespan
#print axioms input_gradient_weight
#print axioms real_result
#print axioms fake_result
#print axioms agree_iff
end NormLinearFSDP
