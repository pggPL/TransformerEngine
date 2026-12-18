-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsUserbuffers

namespace LinearOpsUB

def override (c : Call) := c.precision = .high ∨ c.precision = .dequant

theorem dispatch (c : Call) (forwardOK : result c ≠ .invalidForward)
    (registered : result c ≠ .missingForward) :
    (fusedForward c = true ↔ c.enabled ∧ ¬override c) ∧ fusedBackward c = c.enabled := by
  cases h : c.precision <;>
    simp [result, h, override, fusedForward, fusedBackward] at * <;> grind

theorem missing_iff (c : Call) : result c = .missingBackward ↔
    c.enabled ∧ override c ∧ c.sp ∧ c.grad ∧ ¬c.regular := by
  cases h : c.precision <;> simp [h, result, override] <;> grind

theorem returns_iff (c : Call) : result c = .ok ↔
    ¬c.enabled ∨ (override c ∧ ¬c.grad) ∨ (c.sp ∧ (c.precision = .normal ∨ c.regular)) := by
  cases h : c.precision <;> simp [h, result, override] <;> grind

theorem fallback_iff (c : Call) (requested : override c) :
    (fusedForward c = false ∧ (c.grad → fusedBackward c = false)) ↔
      ¬c.enabled ∨ ¬c.grad := by
  cases h : c.precision <;>
    simp [h, fusedForward, fusedBackward, override] at * <;> grind

theorem highPrecision :
    result ⟨true, .high, true, true, false, false, false, false⟩ = .missingBackward := rfl

#print axioms dispatch
#print axioms missing_iff
#print axioms returns_iff
#print axioms fallback_iff
#print axioms highPrecision
end LinearOpsUB
