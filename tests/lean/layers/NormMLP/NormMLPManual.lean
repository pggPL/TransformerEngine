-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPManual

namespace NormMLP.Manual
open NormScatter

def ranks (c : Profile) : Nat := if c.two then 2 else 1

def split (c : Profile) : Bool := c.sharded && !c.checkpoint

def width (c : Profile) : Nat := if c.gate && !c.dw2 then 32 else 16

theorem shapes (c : Profile) :
    trace c =
      (projected 16 16 (ranks c) c.aux (split c && c.dw1),
       if c.dw2 then .wgrad else .activation,
       if split c then [16 * width c / ranks c] else [16, width c]) := by
  simp [trace, ranks, split, projected, width]
  grind

theorem returned_iff (c : Profile) :
    (trace c).1 = projected 16 16 (ranks c) c.aux false ↔
      (c.aux && (split c && c.dw1)) = false := by
  rw [shapes]
  exact projected_iff _ _ _ _ _

theorem operand_iff (c : Profile) :
    (trace c).2.2 = [16, width c] ↔ c.sharded = false ∨ c.checkpoint = true := by
  rw [shapes]
  cases s : c.sharded <;> cases r : c.checkpoint <;> simp [split, s, r]

#print axioms shapes
#print axioms returned_iff
#print axioms operand_iff
end NormMLP.Manual
