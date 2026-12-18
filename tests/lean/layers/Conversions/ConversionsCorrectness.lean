-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Conversions
import Fuser
import ExtractedConversionsCorrectness

namespace L2Checks
open LinearMeta

def expected (compiled : Bool) (c : Flags) (d : Dims) : Observed :=
  let ty := if c.bf16 then DType.bf16 else DType.fp32
  let row := Slot.plain (dense [d.s, d.k, d.n]) ty d.device
  { out := row
    savedX := if c.train then (if c.inputQ then row else .alias .inp) else .absent
    mean := .absent
    inv := if c.train then .plain (dense [d.s, d.k, 1]) .fp32 d.device else .absent
    dx := if c.train then row else .absent
    dw := .absent
    db := .absent
    ctxDType := none
    cleared := if c.train && !compiled then 1 + c.inputQ.toNat else 0 }

theorem admission (compiling badKw quantized strided badShape : Bool) :
    admitted compiling badKw quantized strided badShape =
      if badKw then .valueError else if compiling && !quantized && strided then .runtimeError
      else .ok := by
  cases compiling <;> cases badKw <;> cases quantized <;> cases strided <;> cases badShape <;> rfl

theorem same_metadata (c : Flags) (d : Dims) : real c d = fake c d := by rfl

theorem dispatch (compiling fwd bwd fakeSide : Bool) (c : Flags) (d : Dims) :
    execute compiling fwd bwd fakeSide c d = expected compiling c d := by
  have select : execute compiling fwd bwd fakeSide c d = TEFuser.run compiling (eager c d) (fake c d) := by
    cases compiling <;> cases fwd <;> cases bwd <;> cases fakeSide <;> rfl
  rw [select]
  rcases c with ⟨_ | _, _ | _, g, _ | _⟩ <;> cases compiling <;> rfl

open TEConversions

def mode (c : L2Checks.Flags) : TEConversions.Flags :=
  ⟨c.train, c.inputQ, c.gradQ, false, false, false, false⟩

theorem effective_gradient (c : L2Checks.Flags) (d : Dims) (active : (fake c d).dx ≠ .absent)
    {k : Ops (Vec d.n) ℝ} (h : Arithmetic k) (decode : Vec d.n → Vec d.n)
    (x u g : Vec d.n) {eps : ℝ} (he : 0 < eps) (hx : c.inputQ = false) :
    HasDerivAt (fun t => dot (if c.gradQ then decode g else g)
        (l2 k decode (mode c) (shift x u t) g eps).1)
      (dot ((l2 k decode (mode c) x g eps).2.getD 0) u) 0 := by
  have ht : c.train = true := by
    cases t : c.train
    · simp [fake, t] at active
    · rfl
  let denseMode := {mode c with gradQ := false}
  have hgrad := l2_derivative h decode denseMode x u (if c.gradQ then decode g else g) he ht hx rfl
  simpa [l2_correct h, mode, denseMode] using hgrad

#print axioms admission
#print axioms same_metadata
#print axioms dispatch
#print axioms effective_gradient
end L2Checks

namespace QuantizeChecks
open LinearMeta TEConversions

def packed (q : LinearMeta.Quantizer) (d : Dims) : Slot :=
  .quantized [d.s, d.n] .bf16 d.device .current q
    [⟨.data, dense [d.s, d.n], .u8, d.device⟩, ⟨.scale_inv, dense [1], .fp32, d.device⟩]

def reference (c : Flags) (d : Dims) :=
  let y := quantized c (fun _ => packed .input d) (fun _ => packed .gradOutput d)
    (.alias .inp) (.alias .inp)
  (y.1, y.2.getD .absent)

theorem metadata (c : Flags) (d : Dims) : observed c d = reference c d := by
  apply Prod.ext
  · cases e : c.fp8 <;> cases f : c.fwd <;> cases i : c.inputQ <;>
      simp [observed, reference, quantized, packed, e, f, i]
  · cases t : c.train <;> cases e : c.fp8 <;> cases b : c.bwd <;>
      cases h : c.hasOverride <;> cases i : c.gradQ <;>
      simp [observed, reference, quantized, packed, t, e, b, h, i]

theorem fallback (compiling : Bool) (c : Flags) (d : Dims) (other : Slot × Slot) :
    TEFuser.run (TEFuser.useCustom compiling false false false true true) (observed c d) other =
      reference c d := by
  rw [TEFuser.unregistered, metadata]

def requested (c : Reuse) : Settings :=
  ⟨c.power, !c.override, c.power && !c.override, c.hybrid && !c.override⟩

theorem fresh_iff (c : Reuse) :
    settings c = requested c ↔ c.reset = true ∨
      (c.oldPower = c.power ∧ (c.override = true ∨ c.oldHybrid = c.hybrid)) := by
  rcases c with ⟨p, k, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;>
    simp [settings, requested]

theorem stale_forward :
    let c : Reuse := ⟨false, false, false, false, true, true, true, false⟩
    (settings c).power = false ∧ (requested c).power = true := by decide

theorem stale_backward :
    let c : Reuse := ⟨false, false, false, false, true, false, false, false⟩
    (settings c).hybridGrad = true ∧ (requested c).hybridGrad = false := by decide

#print axioms fresh_iff
#print axioms stale_forward
#print axioms stale_backward
#print axioms metadata
#print axioms fallback
end QuantizeChecks
