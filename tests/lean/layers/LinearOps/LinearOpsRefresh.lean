-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsRefresh

namespace LinearOpsRefresh

def expected (c : Request) : Prop :=
  inputPower c = c.power ∧ weightPower c = c.power ∧
  quantized c = !c.override ∧
  (quantized c → gradPower c = c.power ∧ gradHybrid c = c.hybrid)

theorem fresh_iff (c : Request) :
    expected c ↔ c.reset ∨ c.override ∨
      (c.firstHybrid = c.hybrid ∧ (¬c.persistent ∨ c.firstPower = c.power)) := by
  simp [expected, inputPower, weightPower, quantized, gradPower, gradHybrid]
  grind

theorem stale_dtype :
    let c : Request := ⟨false, false, false, false, false, true, false, false, false, .basic⟩
    quantized c ∧ gradHybrid c ∧ ¬c.hybrid := by decide

theorem stale_scale :
    let c : Request := ⟨false, true, false, false, true, true, true, false, false, .biased⟩
    ¬inputPower c ∧ ¬weightPower c ∧ ¬gradPower c ∧ c.power := by decide

theorem changed_iff (c : Request) :
    pendingPower c ≠ c.firstPower ↔
      c.pending ∧ ¬c.reset ∧ (¬c.persistent ∨ c.override) ∧ c.power ≠ c.firstPower := by
  simp [pendingPower]
  grind

theorem both_iff (c : Request) :
    expected c ∧ pendingPower c = c.firstPower ↔ c.reset ∨
      ((c.override ∨ c.firstHybrid = c.hybrid) ∧
       (c.power = c.firstPower ∨ (¬c.pending ∧ (¬c.persistent ∨ c.override)))) := by
  rw [fresh_iff]
  have := changed_iff c
  grind

theorem changed_backward :
    let c : Request := ⟨false, false, false, false, true, true, true, false, true, .basic⟩
    ¬c.firstPower ∧ pendingPower c := by decide

#print axioms changed_iff
#print axioms both_iff
#print axioms changed_backward
#print axioms fresh_iff
#print axioms stale_dtype
#print axioms stale_scale
end LinearOpsRefresh
