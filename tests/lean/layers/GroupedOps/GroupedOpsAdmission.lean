-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsAdmission

namespace GroupedOps.Public

def AllowedSize (c : Sizes) (batch : Bool) : Prop :=
  0 < c.groups ∧ 0 < c.input ∧ 0 < c.output ∧ c.validType ∧
  if batch then c.axis = 0 ∨ c.axis = -2 else c.explicitAlign → 0 < c.alignment

def BatchedValid (c : Sizes) (x : Input) (mx : Bool) : Prop :=
  AllowedSize c true ∧ x.cuda ∧ x.same ∧ x.validType ∧ ¬x.quantized ∧
  x.groups = c.groups ∧ x.features = c.input ∧ 2 ≤ x.rank ∧ 0 < x.rows ∧
  (x.compute → ¬x.overrideGrad ∧ (mx →
    32 ∣ c.input ∧ 32 ∣ c.output ∧ 32 ∣ c.groups * x.rows ∧ (x.dw → 32 ∣ x.rows)))

def Native (c : Sizes) (h : Platform) (r : Recipe) : Prop :=
  let recent := h.capability ≥ 100
  let aligned := c.explicitAlign → 128 ∣ c.alignment
  h.half ∧ 90 ≤ h.capability ∧ h.capability ≤ 110 ∧
    h.version ≥ 130300 ∧ (recent ∨ h.version ≥ 130400) ∧
    match r with
    | .plain => True
    | .current => recent ∨ h.version ≥ 130500
    | .block => aligned ∧ (recent ∨ h.version ≥ 130600)
    | .mx => recent ∧ aligned
    | .nv => recent ∧ aligned ∧ h.e4m3 ∧
      (if h.rowActivations then h.version ≥ 130400 ∧ h.no4over6
        else ¬h.disableRHT ∧ (h.rowWeights → h.version ≥ 130400))
    | .delayed | .custom => False

def GroupedValid (c : Sizes) (h : Platform) (r : Recipe) (p : Routing) : Prop :=
  AllowedSize c false ∧ p.countOK ∧ (p.fused → p.buffer) ∧
    (p.singleWeight ∨ p.singleBias → Native c h r)

theorem sizes_iff (c : Sizes) (batch : Bool) :
    construct c batch ↔ AllowedSize c batch := by
  cases batch <;> simp [construct, AllowedSize] <;> grind

theorem batch_valid_iff (c : Sizes) (x : Input) (mx : Bool) :
    BatchedValid c x mx ↔ construct c true ∧ validate c x ∧ recipeOK c x mx := by
  rw [sizes_iff]
  simp [BatchedValid, validate, recipeOK, Nat.dvd_iff_mod_eq_zero]
  grind

theorem native_iff (c : Sizes) (h : Platform) (r : Recipe) :
    supports c h r ↔ Native c h r := by
  cases r <;> simp [supports, Native, Nat.dvd_iff_mod_eq_zero] <;> grind

theorem route_iff (p : Routing) (graph : Bool) :
    dispatched p graph ↔
      p.countOK ∧ (p.fused → p.buffer) ∧ (p.singleWeight ∨ p.singleBias → graph) := by
  simp [dispatched]
  grind

theorem grouped_valid_iff (c : Sizes) (h : Platform) (r : Recipe) (p : Routing) (graph : Bool)
    (choice : graph ↔ supports c h r) :
    GroupedValid c h r p ↔ construct c false ∧ dispatched p graph := by
  rw [sizes_iff, route_iff, choice, native_iff]
  rfl

#print axioms sizes_iff
#print axioms batch_valid_iff
#print axioms native_iff
#print axioms route_iff
#print axioms grouped_valid_iff
end GroupedOps.Public
