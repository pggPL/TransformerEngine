-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
import ExtractedMLAMemory

open LayerMemory
namespace MLAStorage

structure Shape where
  seq : Nat
  batch : Nat
  width : Nat
  heads : Nat
  head : Nat
  rotary : Nat
  fp8 : Bool
  fuse : Bool

structure Scratch where
  norm : Nat
  project : Nat
  rotate : Nat
  linear : Nat
  gradNorm : Nat

def mxPlane (m k : Nat) := m * k + ((m + 127) / 128) * ((k + 127) / 128) * 512

namespace Shape
variable (s : Shape)
def tokens := s.seq * s.batch
def channels := s.heads * s.head
def x := 2 * s.tokens * s.width
def gamma := 2 * s.width
def stat := 4 * s.tokens
def table := 2 * s.tokens * s.rotary
def tables := if s.batch > 1 then 2 * s.table else 0
def act := if s.fp8 then mxPlane s.tokens s.width else s.x
def row := if s.fp8 then mxPlane s.tokens s.width else 0
def q := 2 * (s.tokens * s.channels + (s.tokens * s.channels) / 32)
def dq := 2 * s.tokens * s.channels
def elementsW := s.channels * s.width
def weight := if s.fp8 then 2 * mxPlane s.channels s.width else 2 * s.elementsW
def dw := if s.fuse then 0 else 2 * s.elementsW
def main := if s.fuse then 4 * s.elementsW else 0
def resident := s.x + s.gamma + s.weight + s.main + 4 * s.seq * s.rotary
def saved := s.stat + s.act + s.tables
end Shape

variable (s : Shape) (w : Scratch)

def step : Stage → Step
  | .norm => ⟨s.act + s.row + s.stat, w.norm, 0⟩
  | .expand => ⟨s.table, 0, 0⟩
  | .project => ⟨s.q, w.project, 0⟩
  | .dropRow => ⟨0, 0, s.row⟩
  | .rotate => ⟨0, w.rotate, 0⟩
  | .linear => ⟨s.x + s.dw, w.linear, 0⟩
  | .gradNorm => ⟨s.x + s.gamma, w.gradNorm, s.saved + s.x⟩

def fwd := (forward (decide (s.batch > 1)) s.fp8).map (step s w)
def bwd := backward.map (step s w)

def forwardExtra := s.act + s.row + s.stat + max w.norm (s.tables + s.q + w.project)
def backwardExtra := max w.rotate (s.x + s.dw + max w.linear (s.x + s.gamma + w.gradNorm))

theorem projection (live gradLive : Nat) (hasRow : s.row ≤ live) :
    let f := (run s.fp8).map (step s w)
    let b := linearBack.map (step s w)
    valid live f ∧ peak live f = live + s.q + w.project ∧
      endLive live f = live - s.row + s.q ∧
      valid gradLive b ∧ peak gradLive b = gradLive + s.x + s.dw + w.linear ∧
      endLive gradLive b = gradLive + s.x + s.dw := by
  cases h : s.fp8 <;>
    simp [run, linearBack, step, valid, peak, endLive, Shape.row, h] at hasRow ⊢ <;> omega

theorem forward_storage (other : Nat) :
    let entry := other + s.resident
    valid entry (fwd s w) ∧ peak entry (fwd s w) = entry + forwardExtra s w ∧
      endLive entry (fwd s w) = entry + s.saved + s.q := by
  by_cases expanded : s.batch > 1 <;> cases h : s.fp8 <;>
    simp [fwd, forward, expanded, h, step, valid, peak, endLive, forwardExtra,
      Shape.saved, Shape.tables, Shape.row] <;> omega

theorem backward_storage (other : Nat) :
    let entry := other + s.resident
    let incoming := endLive entry (fwd s w) + s.dq
    valid incoming (bwd s w) ∧ peak incoming (bwd s w) = incoming + backwardExtra s w ∧
      endLive incoming (bwd s w) = entry + s.q + s.dq + s.x + s.gamma + s.dw := by
  simp [bwd, backward, step, valid, peak, endLive, backwardExtra, (forward_storage s w other).2.2]
  omega

#print axioms projection
#print axioms forward_storage
#print axioms backward_storage
end MLAStorage
