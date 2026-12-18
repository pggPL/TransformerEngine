-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearManual

namespace NormLinearManual
open NormScatter

def count (c : Request) : Nat := if c.pair then 2 else 1

theorem observation (c : Request) :
    actual c = (projected 16 16 (count c) c.returnNorm (c.manual && c.dw),
      if c.manual && c.returnNorm then (if c.dw then .residual else .presence) else .ok) := by
  rcases c with ⟨m,p,r,z,w⟩
  cases m <;> cases p <;> cases r <;> cases z <;> cases w <;> rfl

theorem shape_iff (c : Request) :
    (actual c).1 = projected 16 16 (count c) c.returnNorm false ↔
    (c.manual && c.returnNorm && c.dw) = false := by
  rw [observation, projected_iff]
  grind

theorem backward_iff (c : Request) :
    (actual c).2 = .ok ↔ (c.manual && c.returnNorm) = false := by
  rw [observation]
  simp
  grind

#print axioms observation
#print axioms shape_iff
#print axioms backward_iff

end NormLinearManual
