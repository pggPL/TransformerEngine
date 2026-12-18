-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedActivationsMemory

namespace ActivationMemory
open LayerMemory

def extra (s : Bytes) : Mode → Nat
  | .gate => s.x
  | .tanh | .tanhGrad | .scaled | .scaledGrad => s.row
  | _ => 0

def output (s : Bytes) : Mode → Nat
  | .gate | .tanh | .tanhGrad => s.x
  | _ => s.y

def retained (s : Bytes) : Mode → Nat
  | .cache | .cacheBlocks => s.cache
  | _ => 0

def gradients (s : Bytes) : Mode → Nat
  | .gate => 2 * s.x
  | .tanhGrad | .scaledGrad => s.x + s.row
  | _ => s.x

def forwardExtra (s : Bytes) : Mode → Nat
  | .gate => 2 * s.x
  | .tanh | .tanhGrad => 4 * s.x
  | .plainBlocks => s.x + s.y + s.fwd
  | .cacheBlocks => s.x + s.y + max s.fwd (s.cache + s.encode)
  | .cache => s.y + max s.fwd (s.cache + s.encode)
  | _ => s.y + s.fwd

def backwardExtra (s : Bytes) : Mode → Nat
  | .gate => 5 * s.x
  | .tanh => 6 * s.x
  | .tanhGrad => max (6 * s.x) (4 * s.x + s.row + s.reduce)
  | .plainBlocks => 2 * s.x + max s.bwd s.x
  | .cacheBlocks => s.x + max s.decode (s.x + max s.bwd s.x)
  | .cache => s.x + max s.decode (s.x + s.bwd)
  | .scaledGrad => s.x + s.row + s.bwd
  | _ => s.x + s.bwd

theorem forward (s : Bytes) (k : Mode) (live : Nat) :
    let f := (steps s k).1
    valid live f ∧ peak live f = live + forwardExtra s k ∧
      endLive live f = live + output s k + retained s k := by
  cases k <;> simp [steps, valid, peak, endLive, output, retained, forwardExtra] <;> omega

theorem backward (s : Bytes) (k : Mode) (base : Nat) :
    let live := base + retained s k
    let b := (steps s k).2
    valid live b ∧ peak live b = live + backwardExtra s k ∧
      endLive live b = base + gradients s k := by
  cases k <;> simp [steps, valid, peak, endLive, gradients, retained, backwardExtra] <;> omega

theorem memory (s : Bytes) (k : Mode) (other : Nat) :
    let live := other + s.x + extra s k
    let f := (steps s k).1
    let b := (steps s k).2
    let incoming := endLive live f + output s k
    valid live f ∧ peak live f = live + forwardExtra s k ∧
      incoming = live + 2 * output s k + retained s k ∧
      valid incoming b ∧ peak incoming b = incoming + backwardExtra s k ∧
      endLive incoming b = live + 2 * output s k + gradients s k := by
  intro live f b incoming
  obtain ⟨vf, pf, ef⟩ := forward s k live
  have h : incoming = live + 2 * output s k + retained s k := by
    unfold incoming f
    rw [ef]
    omega
  exact ⟨vf, pf, h, h.symm ▸ backward s k (live + 2 * output s k)⟩

#print axioms memory
end ActivationMemory
