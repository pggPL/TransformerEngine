-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory

namespace ShapeOpsMemory
open LayerMemory

inductive Op where
  | identity | reshape | add | fork
  deriving DecidableEq

structure Config where
  grad : Bool
  consumed : Bool
  inPlace : Bool
  copyForward : Bool
  copyBackward : Bool

structure Memory where
  ambient : Nat
  elements : Nat
  elementBytes : Nat
  copy : Nat
  add : Nat
  into : Nat

def Memory.bytes (m : Memory) := m.elements * m.elementBytes

structure Trace where
  inputs : Nat
  incoming : Nat
  forward : List Step
  backward : List Step

end ShapeOpsMemory
