-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedConversionsMemory

namespace ConversionStorage
open LayerMemory

structure Sizes where
  rows : Nat
  cols : Nat
  bf16 : Bool
  external : Nat
  quantizedX : Nat
  quantizedG : Nat
  fwdScratch : Nat
  bwdScratch : Nat

def dense (s : Sizes) := s.rows * s.cols * (if s.bf16 then 2 else 4)
def entry (c : Mode) (s : Sizes) := s.external + if c.inputQ then s.quantizedX else dense s
def incoming (c : Mode) (s : Sizes) :=
  if c.train then (if c.gradQ then s.quantizedG else dense s) else 0

def l2Saved (c : Mode) (s : Sizes) :=
  if c.train then s.rows * 4 + (if c.inputQ then dense s else 0) else 0

def l2FwdExtra (c : Mode) (s : Sizes) :=
  dense s + s.fwdScratch + (if c.inputQ then dense s else 0) + (if c.train then s.rows * 4 else 0)

def l2BwdExtra (c : Mode) (s : Sizes) :=
  if c.train then dense s + s.bwdScratch + (if c.gradQ then dense s else 0) else 0

def l2Fwd (c : Mode) (s : Sizes) := forward c (dense s) (s.rows * 4) s.fwdScratch
def l2Bwd (c : Mode) (s : Sizes) := backward c (dense s) (s.rows * 4) s.bwdScratch

theorem l2_forward (c : Mode) (s : Sizes) :
    valid (entry c s) (l2Fwd c s) ∧
    peak (entry c s) (l2Fwd c s) = entry c s + l2FwdExtra c s ∧
    endLive (entry c s) (l2Fwd c s) = entry c s + dense s + l2Saved c s := by
  cases t : c.train <;> cases x : c.inputQ <;>
    simp [l2Fwd, forward, l2FwdExtra, l2Saved, peak, endLive, valid, t, x] <;> omega

theorem l2_backward (c : Mode) (s : Sizes) :
    let start := endLive (entry c s) (l2Fwd c s) + incoming c s
    valid start (l2Bwd c s) ∧ peak start (l2Bwd c s) = start + l2BwdExtra c s ∧
    endLive start (l2Bwd c s) =
      entry c s + dense s + incoming c s + (if c.train then dense s else 0) := by
  rw [(l2_forward c s).2.2]
  cases t : c.train <;> cases x : c.inputQ <;> cases g : c.gradQ <;>
    simp [l2Bwd, backward, l2BwdExtra, l2Saved, peak, endLive, valid, t, x, g] <;> omega

def freshOutput (c : Mode) := c.fp8 && c.fwd && !c.inputQ
def freshGrad (c : Mode) := c.train && c.fp8 && c.bwd && !c.gradQ && !c.hasOverride

def charge (fresh : Bool) (bytes : Nat) := if fresh then bytes else 0

theorem quantize_forward (c : Mode) (s : Sizes) (out : Nat) :
    let steps := qForward c out s.fwdScratch
    valid (entry c s) steps ∧
    peak (entry c s) steps = entry c s + charge (freshOutput c) (out + s.fwdScratch) ∧
    endLive (entry c s) steps = entry c s + charge (freshOutput c) out := by
  cases e : c.fp8 <;> cases f : c.fwd <;> cases i : c.inputQ <;>
    simp [qForward, freshOutput, charge, e, f, i, valid, peak, endLive] <;> omega

theorem quantize_backward (c : Mode) (s : Sizes) (out grad : Nat) :
    let start := endLive (entry c s) (qForward c out s.fwdScratch) + incoming c s
    let steps := qBackward c grad s.bwdScratch
    valid start steps ∧
    peak start steps = start + charge (freshGrad c) (grad + s.bwdScratch) ∧
    endLive start steps = start + charge (freshGrad c) grad := by
  cases t : c.train <;> cases e : c.fp8 <;> cases b : c.bwd <;>
    cases o : c.hasOverride <;> cases g : c.gradQ <;>
    simp [qBackward, freshGrad, charge, t, e, b, o, g, valid, peak, endLive] <;> omega

#print axioms l2_forward
#print axioms l2_backward
#print axioms quantize_forward
#print axioms quantize_backward
end ConversionStorage
