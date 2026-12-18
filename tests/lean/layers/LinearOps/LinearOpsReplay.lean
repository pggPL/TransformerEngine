-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsReplay

namespace LinearOpsReplay

def stages (c : Call) : Nat :=
  let reduction := c.path ≠ .basic ∧ (c.mode = .row ∨ c.mode = .rowSP)
  1 + (if c.path = .biased then 1 else 0) + (if reduction then 1 else 0)

def frontier (c : Call) : Nat :=
  if c.dx || c.dw then 0 else if c.db && decide (c.path = .biased) then 1 else stages c

theorem boundaries (c : Call) :
    length c = stages c ∧
    first c = (if c.reentrant then stages c else frontier c) ∧ second c = frontier c := by
  rcases c with ⟨r,x,w,b,p,m,_,_⟩
  refine ⟨?_,?_,?_⟩
  · cases p <;> cases m <;> rfl
  · cases p <;> cases m <;> cases r <;> first | rfl | cases x <;> cases w <;> cases b <;> rfl
  · cases p <;> cases m <;> cases x <;> cases w <;> cases b <;> rfl

theorem cache_hit (c : Call) :
    (hit c = true ↔ first c = second c) ∧ count c = (if hit c then 1 else 2) := by
  rw [(boundaries c).2.1, (boundaries c).2.2]
  rcases c with ⟨r,x,w,b,p,m,_,_⟩
  cases p <;> cases m <;> cases r <;> simp [stages, frontier, hit, count] <;> grind

#print axioms boundaries
#print axioms cache_hit
end LinearOpsReplay
