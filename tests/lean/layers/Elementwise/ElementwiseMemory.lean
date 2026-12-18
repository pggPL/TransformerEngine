-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedElementwiseMemory

namespace ElementwiseMemory
open LayerMemory

def parameters (s : Bytes) : Mode → Nat
  | .bias | .vector | .quantized => s.bias
  | _ => 0

def output (s : Bytes) : Mode → Nat
  | .eval => 0
  | _ => s.x

def retained (s : Bytes) : Mode → Nat
  | .fused => s.mask
  | .unfused => s.x
  | _ => 0

def gradients (s : Bytes) : Mode → Nat
  | .eval => 0
  | .bias | .vector => s.bias
  | .quantized => s.bias + s.quant
  | _ => s.x

def forwardExtra (s : Bytes) : Mode → Nat
  | .eval => 0
  | .fused => s.x + s.mask + s.fwd
  | .unfused => s.x + max s.sample s.x
  | _ => s.x

def backwardExtra (s : Bytes) (k : Mode) : Nat :=
  gradients s k + match k with
  | .fused => s.bwd
  | .bias => s.reduce
  | .quantized => s.bgrad
  | _ => 0

theorem memory (s : Bytes) (k : Mode) (other : Nat) :
    let live := other + s.x + parameters s k
    let f := (steps s k).1
    let b := (steps s k).2
    let incoming := endLive live f + s.x
    valid live f ∧ peak live f = live + forwardExtra s k ∧
      endLive live f = live + output s k + retained s k ∧
      valid incoming b ∧ peak incoming b = incoming + backwardExtra s k ∧
      endLive incoming b = live + output s k + s.x + gradients s k := by
  cases k <;> simp [steps, valid, peak, endLive, output, retained, gradients,
    parameters, forwardExtra, backwardExtra] <;> omega

#print axioms memory
end ElementwiseMemory
