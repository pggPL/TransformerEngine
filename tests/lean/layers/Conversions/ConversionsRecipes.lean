-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Conversions
import ExtractedConversionsRecipes

namespace QuantizePublic

def ValidConfig (f : Family) (p : Precision) (compiling blackwell : Bool) :=
  (f = .delayed → p = .normal ∧ compiling = false) ∧ (f = .blockFloat → blackwell = false)

theorem valid_iff_python (f : Family) (p : Precision) (compiling blackwell : Bool) :
    ValidConfig f p compiling blackwell ↔ accepted f p compiling blackwell = true := by
  unfold ValidConfig
  cases f <;> cases p <;> cases compiling <;> cases blackwell <;> decide

def reference (f : Family) (grad : Bool) : Slot := match f with
  | .delayed => .delayed grad
  | .current | .power2 => .current grad (f == .power2)
  | .mx8 => .mx8 false false
  | .block | .blockInput | .blockGrad | .blockFloat =>
    let two := f == (if grad then .blockGrad else .blockInput)
    .block (if two then 2 else 1) (f != .blockFloat)
  | .nv4 | .nvRow | .nvAdaptive =>
    .nv4 (f != .nvAdaptive) (f == .nvRow) grad (if !grad && f == .nvAdaptive then 256 else 0)

theorem slots_correct (f : Family) :
    slots f = (reference f false, reference f true) := by cases f <;> rfl

theorem routing (forward backward train inputQ gradQ overridden : Bool) :
    uses forward backward train inputQ gradQ overridden =
      (forward && !inputQ, if train then some (backward && !overridden && !gradQ) else none) := by
  cases forward <;> cases backward <;> cases train <;> cases inputQ <;> cases gradQ <;>
    cases overridden <;> rfl

def applyIf {X : Type} (q : Slot → X → X) (s : Slot) (x : X) (b : Bool) :=
  if b then q s x else x

def extracted {X : Type} (f : Family) (p : Precision) (compiling blackwell : Bool)
    (forward backward train inputQ gradQ : Bool) (q : Slot → X → X) (x g : X) :=
  let u := uses forward backward train inputQ gradQ (p != .normal)
  if accepted f p compiling blackwell then
    some (applyIf q (slots f).1 x u.1, u.2.map (applyIf q (slots f).2 g))
  else none

theorem recipe_values {X : Type} (f : Family) (p : Precision) (compiling blackwell : Bool)
    (forward backward train inputQ gradQ : Bool) (q : Slot → X → X) (x g : X)
    (valid : ValidConfig f p compiling blackwell) :
    extracted f p compiling blackwell forward backward train inputQ gradQ q x g =
      some (TEConversions.quantized ⟨train,inputQ,gradQ,true,p != .normal,forward,backward⟩
        (q (reference f false)) (q (reference f true)) x g) := by
  unfold extracted
  rw [(valid_iff_python ..).mp valid, routing, slots_correct]
  cases train <;> rfl

#print axioms valid_iff_python
#print axioms slots_correct
#print axioms routing
#print axioms recipe_values
end QuantizePublic
