-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPAAdmission

namespace DPAPublic

def ValidConfig (c : Invalid) : Prop :=
  ¬c.badDiv ∧ ¬c.badKind ∧ ¬c.badMask ∧ ¬c.badWindow ∧
  ¬c.badDevice ∧ ¬c.badDtype ∧ ¬c.badKV ∧ ¬c.badQK ∧ ¬c.badV ∧ ¬c.badGroups ∧
  ¬c.badTHD ∧ ¬c.badOffsets ∧ ¬c.badCap ∧ ¬c.missing ∧ ¬c.unavailable

theorem valid_iff_python (c : Invalid) : ValidConfig c ↔ accepts c := by
  simp [ValidConfig, accepts]

def prepare (c : Init) : Prepared :=
  let n := if c.group then 4 else if c.tp then 2 else 1
  let tracker := c.tracker && !c.sp
  ⟨n, (if c.gqa then 4 else 8) / n, 64, if c.split then 32 else 64,
    if c.learn || c.fixed then 8 / n else 0, c.learn, tracker, tracker && c.dropout⟩

theorem constructor (c : Init) : constructed c = prepare c := by
  simp only [constructed, prepare]
  congr 1 <;> grind

def reselect (c : Change) : Bool :=
  c.invalidate || c.recipe || c.evalMode || c.replay || (!c.noGrad && (c.queryGrad || c.valueGrad))

theorem cache_hit (c : Change) :
    cacheResult c =
      ⟨reselect c, !c.noGrad && (c.queryGrad || c.valueGrad), reselect c, false⟩ := by
  simp only [cacheResult, reselect]
  congr 1 <;> grind

def unsupported (c : Compile) : Bool :=
  (c.fp8 && (c.dpa || c.mha)) || c.cp || c.replay || c.policies ||
  (c.thd && (c.missingQ || c.missingKV)) || (!c.declared && c.strided && c.shared) ||
  (c.tracker && c.dropout)

theorem graph_break (c : Compile) : eagerRequired c = unsupported c := by
  simp only [eagerRequired, unsupported]
  grind (splits := 18)

theorem context_parallel (c : Distributed) :
    let world := if c.hierarchical then 6 else if c.cp then 2 else 1
    let len := if c.thd then 5 else 5 * world
    publicRoute c = ⟨world, if c.hierarchical then 2 else 1, c.hierarchical || c.cp,
      len, len, !c.left, if c.cap then 3 else 0, if c.scale then 2 else 1, if c.third then 3 else 1⟩ := by
  simp only [publicRoute]
  congr 1 <;> grind

theorem fused_break (c : Fused) :
    fusedEager c = (c.missing || c.offload || c.fp8 || c.cp || c.fa2 || c.score) := by
  simp only [fusedEager]
  grind

#print axioms context_parallel
#print axioms fused_break
#print axioms valid_iff_python
#print axioms constructor
#print axioms cache_hit
#print axioms graph_break

end DPAPublic
