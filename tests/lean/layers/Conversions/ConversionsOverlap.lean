-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedConversionsOverlap

namespace QuantizeOverlap

def requested (fp8 backward override packed : Bool) :=
  fp8 && backward && !override && !packed

def independent (fp8 backward override packed : Bool) : Outcome :=
  if requested fp8 backward override packed then .original else .identity

theorem missing_iff (f b h p : Bool) (s : Schedule) :
    observed f b h p s = .missing ↔ requested f b h p = true ∧ s = .off := by
  cases s <;> cases f <;> cases b <;> cases h <;> cases p <;> decide

theorem preserved_iff (f b h p : Bool) (s : Schedule) :
    observed f b h p s = independent f b h p ↔
      requested f b h p = false ∨ s = .none ∨ s = .same := by
  cases s <;> cases f <;> cases b <;> cases h <;> cases p <;> decide

theorem one_intervening_call :
    observed true true false false .none = .original ∧
    observed true true false false .off = .missing ∧
    observed true true false false .different = .mx := by decide

variable {α : Type}

def applyTo (original power mx : α → α) (g : α) : Outcome → Option α
  | .identity => some g
  | .original => some (original g)
  | .power => some (power g)
  | .mx => some (mx g)
  | .missing => none

theorem gradient_iff (original power mx : α → α) (g : α) (f b h p : Bool) (s : Schedule) :
    applyTo original power mx g (observed f b h p s) =
      some (if requested f b h p then original g else g) ↔
    requested f b h p = false ∨ s = .none ∨ s = .same ∨
      (s = .new ∧ power g = original g) ∨ (s = .different ∧ mx g = original g) := by
  cases f <;> cases b <;> cases h <;> cases p <;> cases s <;>
    simp [applyTo, observed, requested]

#print axioms missing_iff
#print axioms preserved_iff
#print axioms one_intervening_call
#print axioms gradient_iff

end QuantizeOverlap
