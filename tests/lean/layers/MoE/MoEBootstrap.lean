-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoEBootstrap
import MoERouting
import MoEOverlap

namespace MoE.Bootstrap

theorem bootstrap (g : Group) : bootRejects g = false ↔ Valid g := by
  cases h : g.capacity <;> simp [bootRejects,Valid,h,Bool.or_eq_false_iff] <;> grind

theorem runtime (x : Runtime) : runtimeRejects x = false ↔ Supported x := by
  simp [runtimeRejects,Supported,Bool.or_eq_false_iff]
  grind

theorem policy (override : Option Bool) (allow torch : Bool) :
    configured override allow torch = override.getD (!allow || torch) := by
  cases override with
  | none => cases allow <;> cases torch <;> rfl
  | some value => cases value <;> cases allow <;> cases torch <;> rfl

theorem reproducibility (fixedOrder allow torch warn : Bool) :
    verdict fixedOrder allow torch warn =
      if fixedOrder || (allow && !torch) then .proceed
      else if warn then .warning else .reject := by
  cases fixedOrder <;> cases allow <;> cases torch <;> cases warn <;> rfl

theorem window (w : Routing.Window) (x : Runtime)
    (override : Option Bool) (initialAllow initialTorch allow torch warn : Bool) :
    let fixedOrder := configured override initialAllow initialTorch
    (¬ Routing.windowRejects w ∧ runtimeRejects x = false ∧ verdict fixedOrder allow torch warn ≠ .reject) ↔
      Routing.ValidWindow w ∧ Supported x ∧
      ((!allow || torch) → warn ∨ override.getD (!initialAllow || initialTorch)) := by
  simp only [Routing.window,runtime,reproducibility,policy]
  cases allow <;> cases torch <;> cases warn <;>
    cases override.getD (!initialAllow || initialTorch) <;> simp

open MoE.Overlap

def system (eager : Bool) : Group :=
  ⟨4,2,if eager then none else some 1024,false,false,true,false,false,0⟩

def launch (eager : Bool) : Runtime :=
  ⟨false,true,false,false,false,false,true,64,eager,false⟩

def model (mx eager : Bool) : Routing.Window :=
  let recipe := if mx then Routing.Recipe.mx else .none
  let cfg := Routing.Config.mk true true 10 0 true true 256 512 768 256 false
    3 3 recipe true false recipe recipe (!eager) 1024 true true 32 true false true false
  let channels := Routing.Channels.mk false false (some 0) (some 1) (some 0) (some 0) (some 1)
  ⟨cfg,channels,true,true,true,false,true,512,512⟩

def Joint (g : Group) (w : Routing.Window) (x : Runtime) :=
  Valid g ∧ Routing.ValidWindow w ∧ Supported x ∧
  g.capacity.isNone = x.eager ∧ w.config.fixed = !x.eager ∧
  g.zeroCopy = w.config.zeroCopy ∧ g.topK = 2 ∧ w.config.groups = 3 ∧
  w.config.hidden = 512 ∧ w.config.ffn = 768 ∧ w.config.chunk = 256 ∧
  (w.config.fixed → g.capacity = some 1024 ∧ w.config.capacity = 1024)

theorem examples (mx eager : Bool) : Joint (system eager) (model mx eager) (launch eager) := by
  cases mx <;> cases eager <;>
    simp [Joint,system,model,launch,Valid,Supported,Routing.ValidWindow,Routing.Eligible,
      Routing.Ready,Routing.Chunk,Routing.Tile,Routing.Transport,Routing.Internal]

theorem execution {g : Group} {w : Routing.Window} {x : Runtime}
    (valid : Joint g w x) (allow torch warn dx extra first second : Bool) :
    let mx := w.config.recipe == .mx
    let train := dx || first || second
    bootRejects g = false ∧ ¬ Routing.windowRejects w ∧ runtimeRejects x = false ∧
    verdict (configured none allow torch) allow torch warn = .proceed ∧
    w.config.send = w.config.recipe ∧ w.config.receive = w.config.recipe ∧
    calls g.capacity.isNone train = (if x.eager then ["prepare"] else []) ++
      ["dispatch","combine"] ++ (if train then ["combineB","dispatchB"] else []) ∧
    (train → stash mx first second = activations mx first second ++ persistent mx ∧
      gemm mx first second = MoE.Overlap.backward mx first second ∧
      MoE.Overlap.reverse dx extra =
        [if extra then "copy" else "zero", slot dx "dx", slot dx "dw"]) := by
  obtain ⟨group,ready,run,eager,_⟩ := valid
  have required := Routing.uniform_transport _ ((Routing.eligibility _).mpr ready.1)
  refine ⟨(bootstrap _).mpr group,(Routing.window _).mpr ready,(runtime _).mpr run,
    ?_,required.1.symm,required.2.symm,?_,?_⟩
  · cases allow <;> cases torch <;> cases warn <;> rfl
  · rw [eager,schedule]
  · intro _
    have data := storage (w.config.recipe == .mx) first second
    exact ⟨data.1, data.2.2, gradients dx extra⟩

#print axioms examples
#print axioms execution
#print axioms bootstrap
#print axioms runtime
#print axioms policy
#print axioms reproducibility
#print axioms window

end MoE.Bootstrap
