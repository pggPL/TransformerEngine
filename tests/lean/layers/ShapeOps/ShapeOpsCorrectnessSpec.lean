-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata
import ShapeOps

namespace ShapeMeta

structure Slot where
  shape : List Nat
  strides : List Nat
  dtype : LinearMeta.DType
  device : Nat
  storage : Nat

structure Arguments where
  x : Slot
  e : Slot
  g : Slot
  h : Slot
  target : List Nat

structure Primitives where
  reshape : Slot → List Nat → Slot
  add : Slot → Slot → Slot
  addInto : Slot → Slot → Slot

structure Observation where
  output : Slot
  extra : Option Slot
  dx : Option Slot
  de : Option Slot
  saved : Option (List Nat)
  extraAfter : Slot
  gradAfter : Slot
  aliasesExtra : Bool
  aliasesGrad : Bool

end ShapeMeta
