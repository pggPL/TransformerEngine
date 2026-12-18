-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedCalibration

namespace GroupedCalibration
open GroupedAdmission

variable {e : Nat} (c : Request e)

theorem missing_iff (i : Fin (e+1)) :
    missing c i ↔ c.calibration ∧ c.recipe = .plain := by
  dsimp only [missing]
  split <;> simp [route, native, i.isLt] <;> grind

theorem public_failure (h : PythonAccepts c) (plain : c.recipe = .plain) :
    (observed c ↔ missing c 0) ∧ (PythonAccepts c ∧ ¬missing c 0 ↔ c.calibration = false) := by
  simp [missing_iff, observed, plain, h]

#print axioms missing_iff
#print axioms public_failure
end GroupedCalibration
