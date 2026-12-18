-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsAdmission
import GroupedOpsCorrectness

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

namespace GroupedOps.Complete

open Correctness Public

structure Call where
  batch : Bool
  flags : Flags
  front : Bool
  middle : List ℕ
  platform : Platform
  overwrite : Bool
  buffer : Bool

def sizes (a : Call) : Sizes := ⟨3,128,256,if a.front then 0 else -2,true,1,true⟩

def input (a : Call) : Public.Input :=
  ⟨3,128,a.middle.length + 2,a.middle.prod,true,true,true,false,false,false,a.flags.dw⟩

def route (a : Call) : Routing :=
  ⟨a.flags.sw, a.flags.sb && a.flags.bias, a.flags.fuse, a.buffer, true⟩

def config (a : Call) : Config :=
  ⟨a.flags.bias, !a.batch && a.flags.scaled, a.flags.dw, !a.batch || a.flags.db,
    a.flags.fuse, a.overwrite, a.flags.graph⟩

def Ready (a : Call) : Prop :=
  (a.flags.fuse → a.flags.dw → a.buffer) ∧
  if a.batch then
    (a.middle = [] ∨ a.middle = [5] ∨ a.middle = [5,7]) ∧ BatchedValid (sizes a) (input a) false
  else
    a.platform.half ∧ (a.flags.graph ↔ Native (sizes a) a.platform .plain) ∧
      GroupedValid (sizes a) a.platform .plain (route a)

def Selected (a : Call) : Prop :=
  construct (sizes a) a.batch ∧
    if a.batch then validate (sizes a) (input a) ∧ recipeOK (sizes a) (input a) false
    else (a.flags.graph ↔ supports (sizes a) a.platform .plain) ∧
      dispatched (route a) a.flags.graph

def extractedMeta (a : Call) :=
  if a.batch then batchMeta a.flags a.front a.middle else groupMeta a.flags

def expected (a : Call) :=
  if a.batch then batchSpec a.flags a.front a.middle else groupSpec a.flags

theorem dispatch (a : Call) (ok : Ready a)
    (backward compiling kw extra opaqueOK supported : Bool) (custom : Meta) :
    Selected a ∧
    TEFuser.run
      (TEFuser.useCustom compiling (registered a.batch backward) kw extra opaqueOK supported)
      (extractedMeta a) custom = expected a := by
  have gate := ok.2
  rw [fallback]
  cases h : a.batch <;> simp [h,Selected,extractedMeta,expected] at gate ⊢
  · have choice := gate.2.1.trans (native_iff _ _ _).symm
    obtain ⟨ctor,routeOK⟩ := (grouped_valid_iff _ _ _ _ _ choice).mp gate.2.2
    exact ⟨⟨ctor,choice,routeOK⟩, grouped_metadata _⟩
  · exact ⟨(batch_valid_iff _ _ _).mp gate.2, batch_metadata _ _ _ gate.1⟩

abbrev Ops := Kernels (Vec 128) (Vec 256) (Mat 256 128) ℝ
abbrev Weights := Fin 3 → Layer 128 256
abbrev Rows := Fin 3 → List (Row 128 256)

def count (a : Call) (i : Fin 3) : ℕ :=
  if a.batch then a.middle.prod else if i = 0 then 128 else if i = 1 then 0 else 256

def Training (a : Call) (w : Weights) (rows : Rows) : Prop :=
  Ready a ∧ ∀ i, (rows i).length = count a i ∧
    (a.flags.dw = false → (w i).v = 0) ∧
    (a.batch → a.flags.db = false → (w i).z = 0)

def sum3 (f : Fin 3 → ℝ) := f 0 + f 1 + f 2

def out (ops : Ops) (a : Call) (w : Weights) (rows : Rows) (i : Fin 3) (t : ℝ) :=
  step a.batch ops (config a) (along (w i) (rows i) t)

theorem layer (a : Call) (w : Weights) (rows : Rows) (train : Training a w rows)
    (ops : Ops) (hk : Contract ops matrix)
    (backward compiling kw extra opaqueOK supported : Bool) (custom : Meta) :
    Selected a ∧
    TEFuser.run
      (TEFuser.useCustom compiling (registered a.batch backward) kw extra opaqueOK supported)
      (extractedMeta a) custom = expected a ∧
    (∀ i t, out ops a w rows i t = reference matrix (config a) (along (w i) (rows i) t)) ∧
    (∀ i, (out ops a w rows i 0).dx.length = count a i) ∧
    HasDerivAt (fun t => sum3 (fun i => loss (rows i) (out ops a w rows i t).y))
      (sum3 fun i => delivered (config a) (w i) (rows i) (out ops a w rows i 0)) 0 := by
  obtain ⟨chosen,observed⟩ := dispatch a train.1 backward compiling kw extra opaqueOK supported custom
  have value (x : Correctness.Input 128 256) :
      step a.batch ops (config a) x = reference matrix (config a) x := by
    cases h : a.batch <;>
      simp only [step, h, config, Bool.false_eq_true, ite_false, ite_true, grouped_correct hk,
        batched_correct hk] <;> rfl
  have deriv (i : Fin 3) := derivative (config a) (w i) (rows i)
    (step a.batch ops (config a)) value (train.2 i).2.1 (by
      cases h : a.batch
      · simp [config,h]
      · simpa [config,h] using (train.2 i).2.2 h)
  refine ⟨chosen,observed,fun _ _ => value _,?_, ((deriv 0).fun_add (deriv 1)).fun_add (deriv 2)⟩
  intro i
  simp [out,value,reference,along,(train.2 i).1]

def sample (batch graph : Bool) : Call :=
  ⟨batch,⟨true,true,true,true,false,true,graph,graph,graph⟩,false,[5,7],
    ⟨if graph then 100 else 80,130600,true,false,false,false,false,false⟩,true,true⟩

theorem inhabited (batch graph : Bool) (w : Weights) (r : Row 128 256) :
    Training (sample batch graph) w
      (fun i => List.replicate (count (sample batch graph) i) r) := by
  cases batch <;> cases graph <;>
    simp [Training,sample,Ready,BatchedValid,GroupedValid,AllowedSize,Native,sizes,input,route]

theorem child_exists : ∃ ops : Ops, Contract ops matrix := by
  let r : Linear (Vec 128) (Vec 256) (Mat 256 128) ℝ := matrix
  let ops : Ops :=
    { tn := affine r
      nn := fun w g => g.map (r.adj w)
      nt := fun x g => (g.zipWith r.outer x).sum
      db := fun g s => (s.map (fun t => (g.zipWith r.scale t).sum)).getD g.sum
      ds := fun g b => g.map (r.dot b)
      mul := r.scale }
  exact ⟨ops,fun _ _ _ _ => rfl,fun _ _ => rfl, fun _ _ => rfl,fun _ => rfl,
    fun _ _ => rfl,fun _ _ => rfl,rfl⟩

#print axioms dispatch
#print axioms layer
#print axioms inhabited
#print axioms child_exists
end GroupedOps.Complete
