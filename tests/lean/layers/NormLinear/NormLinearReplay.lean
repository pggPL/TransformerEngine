-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearReplay

namespace NormLinearReplay
open NormLinearChecked NormMeta

set_option maxHeartbeats 1500000 in
theorem real_result (c : Request) (d : Dims) (f : Format) :
    impl c d f = expected c d f false := by
  simp [impl, expected, bf]
  grind (splits := 24)

set_option maxHeartbeats 1500000 in
theorem fake_result (c : Request) (d : Dims) (f : Format) :
    fake c d f = expected c d f (c.recipe == .block2Weight) := by
  simp [fake, expected, bf]
  grind (splits := 24)

theorem parity_iff (c : Request) (d : Dims) :
    agree (impl c d (native d c.recipe)) (fake c d (native d c.recipe)) ↔ mismatch c = false := by
  rw [agree, real_result, fake_result]
  by_cases h : c.recipe = .block2Weight
  · have exists_weight : (native d .block2Weight).weightBoth ≠ none := by
      simp [native, quantized]
    simp [expected, mismatch, ref, h]
    grind (splits := 24)
  · simp [h, mismatch, expected]

theorem alias_divergence (c : Request) (d : Dims) (f : Format) (h : mismatch c = true)
    (hr : c.reentrant = true) :
    (impl c d f)[7]? = some (ref "new_weight_workspace") ∧
    (fake c d f)[7]? = some (ref "weight_workspace") := by
  rw [real_result, fake_result]
  simp [expected]
  simp [mismatch, hr] at h
  grind (splits := 24)

theorem warm_divergence (c : Request) (d : Dims) (h : mismatch c = true)
    (hr : c.reentrant = false) :
    let f := native d c.recipe
    (impl c d f)[2]? = some f.weightBoth ∧ (fake c d f)[2]? = some none := by
  dsimp only
  rw [real_result, fake_result]
  simp [mismatch, hr] at h
  simp [expected, hr]
  grind

#print axioms warm_divergence
#print axioms real_result
#print axioms fake_result
#print axioms parity_iff
#print axioms alias_divergence

set_option maxHeartbeats 1500000 in
theorem primary (c : Primary) (d : Dims) (f : Format) :
    primaryImpl c d f = primarySlots c d f ∧ agree (primaryImpl c d f) (primaryFake c d f) := by
  cases t : c.train
  · cases h : c.recipe <;>
      simp [primaryImpl, primaryFake, primarySlots, supportsOutput, agree, t, h, bf,
        List.replicate_succ]
  · simp [primaryImpl, primaryFake, primarySlots, agree, t, bf]
    grind (splits := 24)

#print axioms primary

end NormLinearReplay
