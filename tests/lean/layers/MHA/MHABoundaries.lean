-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMHABoundaries

namespace MHA.Boundaries

def policy (c : Recipe) : RecipeResult :=
  let custom := c.custom && !c.override
  let prewire := custom && c.enabled && c.whole
  let y := c.enabled && !c.mx && (c.whole || (c.attention && !custom))
  let q := c.enabled && c.whole && !c.rope && !c.mx && !c.current
  let g := y && !c.current
  ⟨q, y, g, if prewire then !c.rope else q, prewire || y, prewire || g, prewire⟩

theorem recipe (c : Recipe) : c.observed = policy c := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

theorem rope_excludes_fp8 (c : Recipe) (h : c.rope) :
    c.observed.projection = false ∧ c.observed.qRole = false := by
  simp [recipe, policy, h]

theorem roles_iff (c : Recipe) :
    (c.observed.qRole = c.observed.projection ∧ c.observed.dRole = c.observed.attention ∧
     c.observed.gRole = c.observed.grad) ↔
      ¬ (c.enabled ∧ c.custom ∧ ¬ c.override ∧ c.whole ∧ (c.current ∨ c.mx)) := by
  rw [recipe]
  simp [policy]
  grind

def expected (c : Control) : ControlResult :=
  ⟨c.inference && !c.cached, !(c.inference || c.normalized || c.rope || c.offload),
    c.checkpoint, c.rope, c.rope && c.inference, c.rope && c.padded⟩

theorem cache (c : Control) : c.observed = expected c := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

theorem hit_no_allocation (c : Control) (h : c.cached) :
    c.observed.allocate = false := by simp [cache, expected, h]

#print axioms recipe
#print axioms rope_excludes_fp8
#print axioms roles_iff
#print axioms cache
#print axioms hit_no_allocation
end MHA.Boundaries
