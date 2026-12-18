-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
import ExtractedMHAMemory

open LayerMemory
namespace MHAStorage

structure Shape where
  rows : Nat
  encoderRows : Nat
  hidden : Nat
  projected : Nat
  bytes : Nat
  cross : Bool
  preNorm : Bool
  returnNorm : Bool
  returnBias : Bool
  dpaSaved : Nat

structure Scratch where
  q : Nat
  kv : Nat
  dpa : Nat
  out : Nat

namespace Shape
variable (s : Shape)
def x := s.rows * s.hidden * s.bytes
def enc := if s.cross then s.encoderRows * s.hidden * s.bytes else 0
def q := s.rows * s.projected * s.bytes
def kv := 2 * (if s.cross then s.encoderRows else s.rows) * s.projected * s.bytes
def packed := s.q + s.kv
def matrix := s.hidden * s.projected * s.bytes
def proj := s.matrix + s.projected * s.bytes
def lnWeights := if s.preNorm then 2 * s.hidden * s.bytes else 0
def bias := s.hidden * s.bytes
def entry := s.x + s.enc + 3 * s.proj + s.lnWeights + s.matrix + s.bias
def keepNorm := if s.preNorm && s.returnNorm then s.x else 0
def internalNorm := if s.preNorm then 8 * s.rows + (if s.returnNorm then 0 else s.x) else 0
def norm := s.keepNorm + s.internalNorm
def saved := s.packed + s.internalNorm + s.q + s.dpaSaved
def outputs := s.x + s.keepNorm
def incoming := s.outputs + if s.returnBias then s.bias else 0
def dout := s.matrix + if s.returnBias then 0 else s.bias
def dquery := s.x + s.lnWeights + (if s.cross then 1 else 3) * s.proj
def dkv := if s.cross then s.enc + 2 * s.proj else 0
end Shape

variable (s : Shape) (w : Scratch)

def run : Stage → Step
  | .query => ⟨s.q + s.norm, w.q, 0⟩
  | .kv => ⟨s.kv, w.kv, 0⟩
  | .qkv => ⟨s.packed + s.norm, w.q, 0⟩
  | .dpa => ⟨s.q + s.dpaSaved, w.dpa, 0⟩
  | .output => ⟨s.x, w.out, 0⟩

def pull : Stage → Step
  | .output => ⟨s.q + s.dout, w.out, 0⟩
  | .dpa => ⟨s.packed, w.dpa, s.packed + s.dpaSaved + 2 * s.q⟩
  | .qkv => ⟨s.dquery, w.q, s.packed + s.internalNorm⟩
  | .query => ⟨s.dquery, w.q, s.q + s.internalNorm⟩
  | .kv => ⟨s.dkv, w.kv, s.kv⟩

def fwd := (schedule s.cross).map (run s w)
def bwd := (schedule s.cross).reverse.map (pull s w)

def forwardExtra :=
  let kv := if s.cross then s.kv + w.kv else 0
  let core := s.q + s.dpaSaved + max w.dpa (s.x + w.out)
  max kv (s.packed + s.norm + max w.q core)

def backwardExtra :=
  let core := s.saved + s.q + max w.out (s.packed + w.dpa)
  let q := s.packed + s.internalNorm + s.dquery + w.q
  let kv := if s.cross then s.kv + s.dquery + s.dkv + w.kv else 0
  s.dout + max core (max q kv)

private theorem offset_max (x a b : Nat) :
    x + max a b = max (x + a) (x + b) := by omega

private theorem same_peak {a b c d : Nat} (left : a = c) (right : b = d) :
    max a b = max c d := by rw [left, right]

theorem forward_storage (other : Nat) :
    let entry := other + s.entry
    valid entry (fwd s w) ∧ peak entry (fwd s w) = entry + forwardExtra s w ∧
      endLive entry (fwd s w) = entry + s.outputs + s.saved := by
  cases h : s.cross <;>
    simp [fwd, schedule, h, run, peak, endLive, valid, forwardExtra,
      Shape.norm, Shape.packed, Shape.outputs, Shape.saved]
  all_goals simp only [offset_max]
  all_goals repeat' first | apply And.intro | apply same_peak | omega

theorem backward_storage (wf : Scratch) (other : Nat) :
    let persistent := other + s.entry + s.outputs + s.incoming
    let start := endLive (other + s.entry) (fwd s wf) + s.incoming
    valid start (bwd s w) ∧ peak start (bwd s w) = persistent + backwardExtra s w ∧
      endLive start (bwd s w) = persistent + s.dout + s.dquery + s.dkv := by
  simp only [(forward_storage s wf other).2.2]
  cases h : s.cross <;>
    simp [bwd, schedule, h, pull, peak, endLive, valid, backwardExtra,
      Shape.packed, Shape.saved, Shape.dkv]
  all_goals simp only [offset_max, Nat.max_assoc]
  all_goals repeat' first | apply And.intro | apply same_peak | omega

theorem backward_overhead (wf : Scratch) (other : Nat) :
    let start := endLive (other + s.entry) (fwd s wf) + s.incoming
    peak start (bwd s w) - start = backwardExtra s w - s.saved := by
  dsimp only
  rw [(backward_storage s w wf other).2.1, (forward_storage s wf other).2.2]
  omega

#print axioms forward_storage
#print axioms backward_storage
#print axioms backward_overhead
end MHAStorage
