-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPAdmission

namespace NormMLP.Public

def ValidConfig (c : Build) : Prop :=
  c.invalid = false ∧ ¬(c.delay && c.bulkW) ∧ ¬(c.tp && c.odd) ∧
  ((c.tp && c.sp && (c.ag || c.rs || c.rsD || c.bulkD || c.bulkW)) → c.ready)

theorem valid_iff_python (c : Build) : ValidConfig c ↔ accepted c = true := by
  unfold ValidConfig accepted
  grind

def supported (c : Dispatch) : Bool :=
  c.registered && !c.skip && !c.fuse && !c.delay && !c.manual && !c.offload &&
    !c.quantIn && !(c.train && (c.quantOut || c.checkpoint))

theorem dispatch (c : Dispatch) : compiled c = supported c := by
  unfold compiled supported
  grind

def policy (c : Overlap) : OverlapResult :=
  let seq := c.tp && c.sp
  let bulk := seq && !c.rsD && !c.mp
  { seq
    gather := seq && c.ag
    scatter := seq && c.rs
    grad := seq && (c.rsD || (c.mp && c.bulkD))
    bulkD := bulk && c.bulkD
    bulkW := bulk && c.bulkW
    fc1 := seq && (c.ag || c.rsD || c.bulkD || c.bulkW)
    fc2 := seq && (c.ag || c.rs) }

theorem backend (c : Overlap) : overlap c = policy c := by
  simp [overlap, policy]
  grind

def parameters (c : Layout) : LayoutResult :=
  let width := 128 / (if c.tp then 2 else 1)
  let apply := c.bias && !c.returnB
  { fc1Width := (if c.gated then 2 else 1) * width
    fc2Width := width
    seq := c.tp && c.sp
    beta := !c.rms
    bias1 := c.bias
    bias2 := apply && !c.parallel
    added := apply && c.parallel
    aux := c.aux }

theorem public_layout (c : Layout) : layout c = parameters c := by
  cases h : c.tp <;> cases g : c.gated <;> simp [h, g, layout, parameters] <;> grind

def visibleWeights (c : Cache) : CacheResult :=
  let enabled := c.known && !c.sharded
  let visible := enabled && !(c.compile && c.first)
  ⟨enabled, visible && c.present1, visible && c.present2⟩

theorem workspaces (c : Cache) : cache c = visibleWeights c := by
  simp [cache, visibleWeights]
  grind

theorem recipeAdmitted (r : Recipe) (p : Precision) (compile : Bool) :
    admitted r p compile = true ↔ p = .normal ∧ (r = .delayed → compile = false) := by
  cases r <;> cases p <;> cases compile <;> decide

#print axioms recipeAdmitted
#print axioms valid_iff_python
#print axioms backend
#print axioms public_layout
#print axioms dispatch
#print axioms workspaces

end NormMLP.Public
