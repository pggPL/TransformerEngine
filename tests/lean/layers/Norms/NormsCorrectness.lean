-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Fuser
import Norms
import ExtractedNormsCorrectness

namespace NormChecks
open LinearMeta TENorm

def expected (compiled : Bool) (c : Flags) (d : Dims) : Observed :=
  let ty := if c.amp then DType.bf16 else DType.fp32
  let inner := if c.multi then [d.n, d.g] else [d.n]
  let matrix := Slot.plain (dense ([d.s, d.k] ++ inner)) ty d.device
  let param := Slot.plain (dense inner) ty d.device
  let stat := Slot.plain (dense [d.s * d.k]) .fp32 d.device
  let copy := c.amp || c.inputQ
  { out := matrix
    savedX := if c.train then (if copy then matrix else .alias .inp) else .absent
    mean := if c.train && c.layer then stat else .absent
    inv := if c.train then stat else .absent
    dx := if c.train then matrix else .absent
    dw := if c.train then param else .absent
    db := if c.train && c.layer then param else .absent
    ctxDType := if c.train then some ty else none
    cleared := if c.train && !compiled then 1 + c.layer.toNat + copy.toNat else 0 }

theorem admission (compiling badKw quantized strided badShape : Bool) :
    admitted compiling badKw quantized strided badShape =
      if badKw then .valueError else if compiling && !quantized && strided then .runtimeError
      else if badShape then .valueError else .ok := by
  cases compiling <;> cases badKw <;> cases quantized <;> cases strided <;> cases badShape <;> rfl

theorem same_metadata (c : Flags) (d : Dims) : real c d = fake c d := by rfl

theorem dispatch (compiling fwd bwd fakeSide : Bool) (c : Flags) (d : Dims) :
    execute compiling fwd bwd fakeSide c d = expected compiling c d := by
  have select : execute compiling fwd bwd fakeSide c d = TEFuser.run compiling (eager c d) (fake c d) := by
    cases compiling <;> cases fwd <;> cases bwd <;> cases fakeSide <;> rfl
  rw [select]
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, g, _ | _⟩ <;> cases compiling <;> rfl

def currentScaling (c : OutputConfig) (d : Dims) : Slot :=
  let front := [d.s, d.k] ++ if c.multi then [d.n] else []
  let shape := front ++ [d.g]
  let transpose := c.column && !c.nonTN && (!c.multi || (d.n == 1))
  let optional : List Buffer :=
    if transpose then [⟨.transpose, dense (d.g :: front), .u8, d.device⟩] else []
  .quantized shape .bf16 d.device .current .output
    (⟨.data, dense shape, .u8, d.device⟩ :: (optional ++ [⟨.scale_inv, dense [1], .fp32, d.device⟩]))

theorem quantized_output (c : OutputConfig) (d : Dims) (one : c.singleton = (d.n == 1)) :
    eagerOutput c d = currentScaling c d ∧ realOutput c d = currentScaling c d ∧
      fakeOutput c d = currentScaling c d := by
  have h : eagerOutput c d = currentScaling c d := by
    rcases c with ⟨multi, singleton, col, nonTN, train⟩
    change singleton = (d.n == 1) at one
    subst singleton
    by_cases h : d.n = 1 <;> cases multi <;> cases col <;> cases nonTN <;>
      simp [eagerOutput, currentScaling, h]
  exact ⟨h, h, h⟩

def channels (c : Flags) (d : Dims) := if c.multi then d.n * d.g else d.n

theorem registered_derivative (c : Flags) (d : Dims) (zero : Bool)
    (active : (fake c d).dx ≠ .absent)
    {k : Native (d.s * d.k) (channels c d)} (h : Contracts k)
    (x u g : Mat (d.s * d.k) (channels c d)) (w b v z : Vec (channels c d))
    {eps : ℝ} (he : 0 < eps) :
    HasDerivAt (fun t => pair g (extracted k c.layer c.train zero (move x u t) g
      (shift w v t) (shift b z t) eps).1)
      (let grad := (extracted k c.layer c.train zero x g w b eps).2.getD (0, 0, none)
       pair grad.1 u + dot grad.2.1 v + dot (grad.2.2.getD 0) z) 0 := by
  cases ht : c.train
  · simp [fake, ht] at active
  · exact norms_derivative h c.layer zero x u g w b v z he

#print axioms admission
#print axioms same_metadata
#print axioms dispatch
#print axioms quantized_output
#print axioms registered_derivative
end NormChecks
