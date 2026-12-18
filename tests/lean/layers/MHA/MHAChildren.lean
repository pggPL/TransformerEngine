-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMHAChildren

namespace MHA.Children

def accepts (c : Choice) : Bool :=
  !(c.pre && c.badNorm) &&
    (c.fused || (!c.primary && (!c.onMeta || (c.pre && !c.cross))))

def reference (c : Choice) : Result :=
  if !accepts c then .rejected
  else if c.parallel || !c.multi then .fits else .width

theorem partitions (c : Choice) : observed c = reference c := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

theorem view_iff (c : Choice) :
    observed c = .width ↔ accepts c ∧ c.multi ∧ ¬c.parallel := by
  rw [partitions]
  unfold reference
  grind

theorem primary_iff (c : Choice) (active : c.primary) (norm : c.pre → ¬ c.badNorm) :
    observed c ≠ .rejected ↔ c.fused := by
  rw [partitions]
  unfold reference accepts
  grind

def expected (c : Overlap) : Transport :=
  let col := c.active && c.pre
  let bulk := col && !c.scatter && !c.mp
  let requiresInit := c.active && (c.ag || c.rs || (c.pre && (c.scatter || c.bulkD || c.bulkW)))
  ⟨requiresInit, col && c.ag, col && (c.scatter || (c.mp && c.bulkD)),
    bulk && c.bulkD, bulk && c.bulkW, c.active && c.rs, c.active && c.ag⟩

theorem transport (c : Overlap) : route c = expected c := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

#print axioms transport

#print axioms partitions
#print axioms view_iff
#print axioms primary_iff
end MHA.Children
