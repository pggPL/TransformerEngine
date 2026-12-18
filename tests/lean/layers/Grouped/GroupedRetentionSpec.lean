-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedCorrectness

namespace GroupedRetention
open GroupedMetadata

structure Flags where
  grouped : Bool
  packed : Bool
  dx : Bool
  dw : Bool
  bias : Bool
  high : Bool
  dequant : Bool
  save : Bool
  cache : Bool
  delay : Bool
  fuse : Bool

inductive Family where
  | delayed | current | block | mx | nv

inductive Kind where
  | input | weight

inductive Saved where
  | absent
  | raw (x : Slot)
  | quantizedBF16 (f : Family) (kind : Kind) (grouped row col : Bool) (shape : List Nat) (dev : Nat)

structure Children extends GroupedMetadata.Children where
  quant : Family → Kind → Bool → Bool → Bool → List Nat → Nat → Saved

structure Contract (k : Children) : Prop extends GroupedMetadata.Contract k.toChildren where
  encode : ∀ f kind grouped row col shape dev, k.quant f kind grouped row col shape dev =
    .quantizedBF16 f kind grouped row col shape dev

structure Report where
  out : Slot
  inputs : List Saved
  weights : List Saved
  originals : List Slot
  cache : List Saved
  biases : List Slot
  dx : Slot
  dw : List Slot
  db : List Slot
  stored : List Slot

end GroupedRetention
