-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedShapeOpsBroadcast

namespace ShapeBroadcast

def pointwise (c : Request) : Outcome :=
  if c.inPlace && c.wideX && !c.wideE then .forwardError
  else .ok (c.wideX || c.wideE) c.gradX (c.gradX && c.wideE && !c.wideX) (c.wideX && !c.wideE)

def failure (c : Request) := c.grouped && c.gradX && c.wideE && !c.wideX

theorem broadcast (c : Request) :
    result c = if failure c then .backwardError else pointwise c := by
  rcases c with ⟨a,b,c,d,e,f⟩
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> rfl

theorem discrepancy (c : Request) : result c ≠ pointwise c ↔ failure c := by
  rw [broadcast]
  split <;> simp_all [pointwise] <;> split <;> simp

theorem separate (c : Request) : result {c with grouped := false} = pointwise c := by
  rw [broadcast]
  rfl

theorem minimal :
    result ⟨false, true, false, true, false, true⟩ = .backwardError ∧
    result ⟨false, true, false, false, false, true⟩ = .ok true true true false :=
  ⟨rfl, rfl⟩

#print axioms broadcast
#print axioms discrepancy
#print axioms separate
#print axioms minimal

end ShapeBroadcast
