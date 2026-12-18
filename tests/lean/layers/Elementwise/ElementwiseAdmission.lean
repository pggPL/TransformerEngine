-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedElementwiseAdmission

namespace ElementwisePublic

theorem partition (c : Shard) :
    constructed c = if c.tp && !c.one && !c.divisible then none else some (c.tp && !c.one) := by
  rcases c with ⟨t, o, d⟩
  cases t <;> cases o <;> cases d <;> rfl

def ValidConfig (s : Shard) (c : Call) : Prop :=
  ¬c.extra ∧ ¬c.kw ∧ (c.kind = .Bias →
    (s.tp → ¬s.one → s.divisible) ∧ ¬c.onMeta ∧ (c.jit → c.xDense ∧ c.bDense))

def PythonAccepts (s : Shard) (c : Call) : Prop :=
  (c.kind = .Bias → (constructed s).isSome) ∧ allowed c

theorem valid_iff_python (s : Shard) (c : Call) :
    ValidConfig s c ↔ PythonAccepts s c := by
  simp only [ValidConfig, PythonAccepts, partition, allowed]
  grind [Kind]

def needsBackward (f : Flags) :=
  f.grad && (f.dx || (decide (f.kind = .Bias) && f.db))

theorem public_gradients (f : Flags) :
    active f = needsBackward f ∧
    aliasesInput f = (decide (f.kind = .Dropout) && !f.train) ∧
    aliasesGrad f = (needsBackward f &&
      (decide (f.kind = .Bias) || (decide (f.kind = .Dropout) && !f.train))) ∧
    hasDB f = (needsBackward f && decide (f.kind = .Bias)) ∧
    saved f = (needsBackward f && decide (f.kind = .Dropout) && f.train) ∧
    packed f = (saved f && f.low && f.aligned) ∧
    compiled f = (f.jit && needsBackward f && decide (f.kind = .Bias)) := by
  cases h : f.kind <;>
    simp [active, aliasesInput, aliasesGrad, hasDB, compiled, saved, packed, needsBackward, h] <;>
    grind

theorem unfused_failure_iff (c : Endpoint) :
    returns c = false ↔ c.train ∧ c.one := by
  simp only [returns]
  grind

#print axioms partition
#print axioms valid_iff_python
#print axioms public_gradients
#print axioms unfused_failure_iff
end ElementwisePublic
