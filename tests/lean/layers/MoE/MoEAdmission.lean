-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoEAdmission

namespace MoE.Admission

def PythonAccepts (c : Request) : Prop :=
  chunkRejects c = false ∧ dispatchCtor c = false ∧ combineCtor c = false ∧ c.buffer ∧ matching c ∧
  tokens c = false ∧ payloadRejects c = false ∧ routes c = false ∧ experts c = false ∧
  (c.train → incoming c = false)

theorem buffer_iff (c : Request) : matching c ↔ ∀ k, c.agrees k := by
  constructor
  · intro hm k
    unfold matching at hm
    cases k <;> simp [hm]
  · intro h
    simp [matching,h]

theorem valid_iff_python (c : Request) : ValidConfig c ↔ PythonAccepts c := by
  simp [ValidConfig, PythonAccepts, buffer_iff, dispatchCtor, combineCtor, tokens, routes,
    experts, incoming, chunkRejects, payloadRejects, Bool.or_eq_false_iff]
  grind

theorem alignment_gap (z : Int) :
    (alignmentRejects z = false ∧ ¬ ValidAlignment z) ↔ z < 0 := by
  simp [alignmentRejects, ValidAlignment]
  omega

theorem nearest_invalid : alignmentRejects (-1) = false ∧ ¬ ValidAlignment (-1) :=
  (alignment_gap _).mpr (by decide)

theorem compact_scales (hidden : Nat) (blocks : hidden % 32 = 0) :
    ¬ scaleRejects hidden ↔ hidden % 512 = 0 := by
  unfold scaleRejects
  omega

#print axioms buffer_iff
#print axioms valid_iff_python
#print axioms alignment_gap
#print axioms nearest_invalid
#print axioms compact_scales

end MoE.Admission
