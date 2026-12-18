-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedConversionsCustom

namespace QuantizeCustom

def slot (k : Factory) (grad : Bool) : Storage :=
  match k with
  | .delayed => if grad then .e5 else .e4
  | .current => .current
  | .identity => .alias
  | .cast => .copy
  | .invalid => .absent

def reference (f b c o t i g : Bool) (k : Factory) : Result :=
  if (f || b) && k == .invalid then .invalid
  else if (f || b) && k == .delayed && c then .unsupported
  else
    .ok (f.toNat + b.toNat)
      (if f && !i then slot k false else .bypass)
      (if !t then .absent else if b && !o && !g then slot k true else .bypass)

theorem slots (k : Factory) :
    ∀ f b c o t i g, observed f b c o t i g k = reference f b c o t i g k := by
  cases k <;> decide

theorem valid_iff_python (k : Factory) (f b c o t i g : Bool) :
    (∃ n x y, observed f b c o t i g k = .ok n x y) ↔
      (f = false ∧ b = false) ∨ (k ≠ .invalid ∧ (k ≠ .delayed ∨ c = false)) := by
  rw [slots]
  cases k <;> cases f <;> cases b <;> cases c <;> simp [reference]

#print axioms slots
#print axioms valid_iff_python

end QuantizeCustom
