-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMHAAdmission

namespace MHA.Admission

def Groups (c : Args) := c.groups.getD c.heads
def Ranks (c : Args) := c.group.getD c.tp

def ModelScope (c : Args) : Prop := 0 < c.heads ∧ 0 < Groups c ∧ 0 < Ranks c

def PythonChecks (c : Args) : Prop :=
  init c ∧ (∀ t, c.qk = some t → t ∈ sharing.map Prod.fst) ∧ beforeProjection c

def ValidConfig (c : Args) : Prop :=
  ModelScope c ∧ (c.kind = "self" ∨ c.kind = "cross") ∧
  0 < c.layer.getD 1 ∧ Groups c ∣ c.heads ∧ Ranks c ∣ Groups c ∧
  (∀ t, c.qk = some t → t = "L2Normalization" ∨ t = "RMSNorm" ∨ t = "LayerNorm") ∧
  (c.bias = "pre_scale_bias" ∨ c.bias = "post_scale_bias" ∨ c.bias = "no_bias" ∨
    c.bias = "alibi") ∧
  (¬ c.policy → ¬ c.invalid ∧ (c.padding → c.mask → c.first ∧ c.second))

theorem partition_iff (c : Args) :
    init c ↔ (c.kind = "self" ∨ c.kind = "cross") ∧
    0 < c.layer.getD 1 ∧ Groups c ∣ c.heads ∧ Ranks c ∣ Groups c := by
  have redundant : ∀ g, g ∣ c.heads → Ranks c ∣ g → Ranks c ∣ c.heads :=
    fun _ h k => Nat.dvd_trans k h
  unfold init Groups Ranks
  unfold Ranks at redundant
  cases h : c.groups <;> cases t : c.layer <;> simp [← Nat.dvd_iff_mod_eq_zero] <;> grind

theorem mask_iff (c : Args) : beforeProjection c ↔
    (c.bias = "pre_scale_bias" ∨ c.bias = "post_scale_bias" ∨
     c.bias = "no_bias" ∨ c.bias = "alibi") ∧
    (¬ c.policy → ¬ c.invalid ∧ (c.padding → c.mask → c.first ∧ c.second)) := by
  simp [beforeProjection]
  grind

theorem admission_iff (c : Args) : ValidConfig c ↔ ModelScope c ∧ PythonChecks c := by
  simp [ValidConfig, PythonChecks, partition_iff, mask_iff, sharing, and_assoc]

theorem shared_norm_iff (t : String) : (t, true) ∈ sharing ↔ t = "L2Normalization" := by
  simp [sharing]

#print axioms admission_iff
#print axioms shared_norm_iff
end MHA.Admission
