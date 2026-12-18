-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedAdmission

namespace ParallelLinear

def Schedule (c : LinearConfig) : Prop :=
  (c.request ∈ c.toRoute.requests c.precision ∧ c.replay ∈ replays) ∨
  (c.request ∈ c.toRoute.inference ∧ c.replay = .off)

def Saves (c : LinearConfig) : Prop :=
  c.recipe = .delayed → c.request.needsWeight = true → c.save = false

private theorem save_options (c : LinearConfig) (qs : List Request) :
    (∃ o ∈ c.toRoute.saveOptions qs, c.request ∈ o.1 ∧ c.save ∈ o.2) ↔
      c.request ∈ qs ∧ Saves c := by
  simp only [Route.saveOptions, Saves, beq_iff_eq]
  split
  · split
    · rename_i h empty
      have no : c.request ∈ qs → c.request.needsWeight = true := by
        intro mem
        by_contra hn
        have hmem : c.request ∈ qs.filter (fun q => !q.needsWeight) := by
          simp [mem]
          exact Bool.eq_false_iff.mpr hn
        rw [List.isEmpty_iff.mp empty] at hmem
        contradiction
      simp [h]
      grind
    · simp
      grind
  · simp
    grind

private theorem unpack (c : LinearConfig) :
    ValidConfig c ↔ c.toRoute ∈ routes ∧ c.precision ∈ c.toRoute.precisions ∧
    c.sharding ∈ shards ∧ Schedule c ∧ c.micro ∈ c.toRoute.batches c.sharding ∧
    c.write ∈ c.toRoute.writes ∧ c.bias ∈ biases ∧ Saves c ∧
    c.compiling ∈ c.toRoute.switches ∧ c.extra ∈ returns := by
  simp only [ValidConfig, blocks, List.bind_eq_flatMap, List.mem_flatMap,
    List.pure_def, List.mem_cons, List.not_mem_nil, or_false, Block.covers, Schedule]
  constructor
  · rintro ⟨b, ⟨r, hr, p, hp, s, hs, pair, hpair, o, ho, rfl⟩,
      rfl, rfl, rfl, hreq, hm, hw, hb, hrp, hv, hc, he⟩
    obtain ⟨hq, hsave⟩ := (save_options c pair.1).mp ⟨o, ho, hreq, hv⟩
    refine ⟨hr, hp, hs, ?_, hm, hw, hb, hsave, hc, he⟩
    rcases hpair with rfl | rfl
    · exact .inl ⟨hq, hrp⟩
    · exact .inr ⟨hq, by simpa using hrp⟩
  · rintro ⟨hr, hp, hs, h, hm, hw, hb, hv, hc, he⟩
    rcases h with ⟨hreq, hrp⟩ | ⟨hreq, hrp⟩
    · obtain ⟨o, ho, hq, hsave⟩ := (save_options c _).mpr ⟨hreq, hv⟩
      exact ⟨_, ⟨_, hr, _, hp, _, hs, _, .inl rfl, o, ho, rfl⟩,
        rfl, rfl, rfl, hq, hm, hw, hb, hrp, hsave, hc, he⟩
    · obtain ⟨o, ho, hq, hsave⟩ := (save_options c _).mpr ⟨hreq, hv⟩
      exact ⟨_, ⟨_, hr, _, hp, _, hs, _, .inr rfl, o, ho, rfl⟩,
        rfl, rfl, rfl, hq, hm, hw, hb, by simpa using hrp, hsave, hc, he⟩

def Write.isDelayed (w : Write) :=
  w == .delayed || w == .delayedFused || w == .delayedOverwrite

def Overlap.bulkWeight (o : Overlap) :=
  o == .bulkW || o == .bulkDW || o == .agFbulkW || o == .agFbulkDW

def Precision.overrides (p : Precision) := p == .high || p == .dequant

def Recipe.custom (r : Recipe) :=
  r == .identity || r == .hybrid || r == .mx4 || r == .nvSingle || r == .nvInputSingle

def ModelScope (c : LinearConfig) : Prop :=
  c.toRoute ∈ routes ∧ (c.precision = .plain ↔ c.recipe = .plain ∨ c.recipe = .identity) ∧
  c.sharding ∈ shards ∧ Schedule c ∧ c.micro ∈ c.toRoute.batches c.sharding ∧
  c.bias ∈ biases ∧ c.extra ∈ returns

def PythonAccepts (c : LinearConfig) : Prop :=
  Python.recipeOK c.recipe c.precision c.compiling = true ∧
  Python.storeRejects c.write.isDelayed c.overlap.bulkWeight = false ∧
  Python.saveRejects (c.request != .inference && c.request != .output) c.request.needsWeight
    c.precision.overrides c.save (c.recipe != .plain) (c.recipe == .delayed) c.recipe.custom = false ∧
  ∀ fp8Buffer, Python.backwardRejects c.request.needsWeight c.write.isDelayed
    (c.overlap.bulkWeight && !c.precision.overrides) fp8Buffer = false

private theorem writes (r : Route) (w : Write) :
    w ∈ r.writes ↔ Python.storeRejects w.isDelayed r.overlap.bulkWeight = false := by
  unfold Route.writes
  generalize r.overlap = o
  cases o <;> cases w <;> decide

private theorem precision (r : Route) (p : Precision) (compiling : Bool) :
    p ∈ r.precisions ∧ compiling ∈ r.switches ↔
    (p = .plain ↔ r.recipe = .plain ∨ r.recipe = .identity) ∧
    Python.recipeOK r.recipe p compiling = true := by
  unfold Route.precisions Route.switches
  generalize r.recipe = recipe
  cases recipe <;> cases p <;> cases compiling <;> decide

private theorem input (c : LinearConfig)
    (ok : Python.recipeOK c.recipe c.precision c.compiling = true) :
    Saves c ↔ Python.saveRejects (c.request != .inference && c.request != .output)
      c.request.needsWeight c.precision.overrides c.save (c.recipe != .plain)
      (c.recipe == .delayed) c.recipe.custom = false := by
  by_cases h : c.recipe = .delayed
  · simp [h, Python.recipeOK] at ok
    simp [Saves, h, Python.saveRejects, Recipe.custom, Precision.overrides,
      Request.needsWeight]
    grind
  · simp [Saves, h, Python.saveRejects]

theorem valid_iff_python (c : LinearConfig) : ValidConfig c ↔ ModelScope c ∧ PythonAccepts c := by
  rw [unpack, writes]
  have hp := precision c.toRoute c.precision c.compiling
  have hb : Python.storeRejects c.write.isDelayed c.overlap.bulkWeight = false →
      ∀ fp8Buffer, Python.backwardRejects c.request.needsWeight c.write.isDelayed
        (c.overlap.bulkWeight && !c.precision.overrides) fp8Buffer = false := by
    simp [Python.storeRejects, Python.backwardRejects]
    grind
  unfold ModelScope PythonAccepts
  have hi := input c
  grind

def CompileFlags.common (c : CompileFlags) :=
  c.debug || c.distributed || c.quantized || c.manual || c.offload || c.fuse || (c.fp8 && c.skip)

def CompileFlags.separateDX (c : CompileFlags) :=
  c.grad && c.dx && !c.bulk && (!c.rs || c.mp)

theorem early_fallback (c : CompileFlags) :
    Python.early c = (c.common || (c.store && c.delay) ||
      (c.output && c.grad && (c.dx || c.dw || (c.hasBias && c.db))) ||
      (c.extra && c.grad && c.dx) || (c.fp8 && c.fp8Grad && c.separateDX)) := by
  simp only [Python.early, CompileFlags.common, CompileFlags.separateDX,
    Bool.not_or, Bool.not_and, Bool.not_not, Bool.and_assoc]
  ac_rfl

theorem late_fallback (c : CompileFlags) :
    Python.late c = (c.common || c.store || c.unregistered ||
      (c.output && c.grad && (c.dx || c.dw || c.db)) || (c.quantDX && c.separateDX)) := by
  simp only [Python.late, CompileFlags.common, CompileFlags.separateDX,
    Bool.not_or, Bool.not_and, Bool.not_not, Bool.and_assoc]
  ac_rfl

#print axioms early_fallback
#print axioms late_fallback
#print axioms valid_iff_python
end ParallelLinear
