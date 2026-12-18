-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearAdmission

namespace NormLinearPublic

def PythonAccepts (c : Config) : Prop :=
  constructorOK c.args = true ∧ recipeOK c.recipe c.precision c.compiling = true

set_option maxHeartbeats 1000000 in
theorem constructor (c : Constructor) : constructorOK c = true ↔ Constructible c := by
  unfold constructorOK Constructible
  grind (splits := 24)

theorem valid_iff_python (c : Config) : ValidConfig c ↔ ModelScope c ∧ PythonAccepts c := by
  unfold ValidConfig ModelScope PythonAccepts
  rw [constructor]
  generalize Constructible c.args = ok
  cases c.recipe <;> cases c.precision <;> cases c.compiling <;> simp [recipeOK]

theorem transport_correct (c : Overlap) : overlap c = transport c := by
  apply Transport.ext <;> simp [overlap, transport] <;> grind

set_option maxHeartbeats 1000000 in
theorem dispatch_correct (c : Dispatch) : dispatch c = target c := by
  apply Routing.ext <;> simp [dispatch, target, NormLinearChecked.supported] <;> grind (splits := 24)

theorem arguments_correct (c : Wiring) : wiring c = expected c := by
  apply Arguments.ext <;> simp [wiring, expected]
  grind

open NormLinearChecked NormLinear Joint

def localConfig (c : Train) : Config :=
  ⟨{ delay := c.delay, rms := c.rms }, if c.fp8 then .current else .plain,
   if c.fp8 then .normal else .plain, false⟩

theorem local_valid (c : Train) : ValidConfig (localConfig c) := by
  cases h : c.fp8 <;> simp [ValidConfig, localConfig, Constructible, h]

theorem public_training {m n k : ℕ} {u : Norm m k} {t : Tex n k}
    (ht : TexContracts t) (hu : FusedContract u) (q : Quant m n k)
    (c : Train) (a : Inputs m n k) (old : TELinear.Mat n k) :
    PythonAccepts (localConfig c) ∧
    (constructed u t q c a old = training u q c a old ↔ fault c = false) := by
  exact ⟨((valid_iff_python _).mp (local_valid c)).2, train_iff ht hu q c a old⟩

#print axioms public_training
#print axioms constructor
#print axioms valid_iff_python
#print axioms transport_correct
#print axioms dispatch_correct
#print axioms arguments_correct

end NormLinearPublic
