-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMHA

namespace MHA

variable {T : Type} {m : Modules T} {s : Spec T}

theorem operands_correct (h : Projections m s) (c : Config) (a : Inputs T) :
    extractedOperands m c a = operands s c a := by
  simp only [extractedOperands, operands, prepare, h.qkv, h.normQKV, h.query, h.normQuery,
    h.kv, h.qNorm, h.kNorm, h.rope]
  cases c.cross <;> cases c.preNorm <;> cases c.qkNorm <;> cases c.rotary <;>
    cases c.normFirst <;> rfl

theorem output_correct (h : Projections m s) (c : Config) (a : Inputs T) (ctx : T) :
    extractedOutput m c a ctx = output s c a ctx := by
  simp only [extractedOutput, output, h.normQKV, h.normQuery, h.project, h.projectWithBias]
  cases c.cross <;> cases c.preNorm <;> cases c.returnBias <;> cases c.returnNorm <;> rfl

theorem forward_correct (h : Contracts m s) (c : Config) (a : Inputs T) :
    extracted m c a = reference s c a := by
  simp only [extracted, reference, operands_correct h.toProjections,
    output_correct h.toProjections, h.attend]

#print axioms forward_correct
end MHA
