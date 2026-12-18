-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormsMemory

namespace NormStorage
open LayerMemory

structure Sizes where
  rows : Nat
  cols : Nat
  external : Nat
  quantizedX : Nat
  quantizedG : Nat
  fwdScratch : Nat
  bwdScratch : Nat

def width (c : Mode) := if c.amp then 2 else 4
def arity (c : Mode) := if c.layer then 2 else 1
def matrix (c : Mode) (s : Sizes) := s.rows * s.cols * width c
def vector (c : Mode) (s : Sizes) := s.cols * width c
def stats (c : Mode) (s : Sizes) := s.rows * 4 * arity c

def entry (c : Mode) (s : Sizes) :=
  s.external + s.cols * 4 * arity c + if c.inputQ then s.quantizedX else s.rows * s.cols * 4

def saved (c : Mode) (s : Sizes) :=
  if c.train then stats c s + (if c.inputQ || c.amp then matrix c s else 0) else 0

def retained (c : Mode) (s : Sizes) := matrix c s + saved c s

def fwdExtra (c : Mode) (s : Sizes) :=
  matrix c s + stats c s + s.fwdScratch +
    (if c.inputQ || c.amp then matrix c s else 0) +
    (if c.amp then arity c * vector c s else 0)

def incoming (c : Mode) (s : Sizes) :=
  if c.train then (if c.gradQ then s.quantizedG else matrix c s) else 0

def gradients (c : Mode) (s : Sizes) :=
  if c.train then matrix c s + arity c * vector c s else 0

def bwdExtra (c : Mode) (s : Sizes) :=
  if c.train then gradients c s + s.bwdScratch +
    (if c.gradQ then matrix c s else 0) + (if c.amp then vector c s else 0)
  else 0

def fwd (c : Mode) (s : Sizes) := forward c (matrix c s) (vector c s) (s.rows * 4) s.fwdScratch
def bwd (c : Mode) (s : Sizes) := backward c (matrix c s) (vector c s) (s.rows * 4) s.bwdScratch

theorem forward_memory (c : Mode) (s : Sizes) :
    valid (entry c s) (fwd c s) ∧
    peak (entry c s) (fwd c s) = entry c s + fwdExtra c s ∧
    endLive (entry c s) (fwd c s) = entry c s + retained c s := by
  cases l : c.layer <;> cases t : c.train <;> cases a : c.amp <;> cases q : c.inputQ <;>
    simp [fwd, forward, retained, saved, fwdExtra, stats, arity, l, t, a, q, valid, peak, endLive] <;>
    omega

theorem backward_memory (c : Mode) (s : Sizes) :
    let start := endLive (entry c s) (fwd c s) + incoming c s
    valid start (bwd c s) ∧ peak start (bwd c s) = start + bwdExtra c s ∧
    endLive start (bwd c s) = entry c s + matrix c s + incoming c s + gradients c s := by
  rw [(forward_memory c s).2.2]
  cases l : c.layer <;> cases t : c.train <;> cases a : c.amp <;>
    cases q : c.inputQ <;> cases g : c.gradQ <;>
    simp [bwd, backward, retained, saved, bwdExtra, gradients, stats, arity, l, t, a, q, g,
      valid, peak, endLive] <;> omega

#print axioms forward_memory
#print axioms backward_memory
end NormStorage
