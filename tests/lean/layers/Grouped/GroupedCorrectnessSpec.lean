-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata

namespace GroupedMetadata

structure Flags where
  bias : Bool
  ret : Bool
  grouped : Bool
  sw : Bool
  sb : Bool
  dx : Bool
  dw : Bool
  delay : Bool
  fuse : Bool
  save : Bool

structure Dims where
  sizes : Fin 3 → Nat
  k : Nat
  n : Nat
  dev : Nat

def Dims.rows (d : Dims) := d.sizes 0 + d.sizes 1 + d.sizes 2

inductive Storage where
  | plainBF16 | groupedBF16 | int64

inductive Slot where
  | absent
  | tensor (layout : LinearMeta.Layout) (format : Storage) (device : Nat)

def dense (shape : List Nat) (kind : Storage) (dev : Nat) :=
  Slot.tensor (LinearMeta.dense shape) kind dev

structure Children where
  plain : List Nat → Nat → Slot
  group : List Nat → Nat → Slot
  split : Nat → Nat → Nat → Slot
  indices : Nat → Nat → Slot

structure Contract (k : Children) : Prop where
  plain : ∀ s d, k.plain s d = dense s .plainBF16 d
  group : ∀ s d, k.group s d = dense s .groupedBF16 d
  split : ∀ m n d, k.split m n d = dense [m, n] .plainBF16 d
  indices : ∀ m d, k.indices m d = dense [m] .int64 d

structure Report where
  out : Slot
  returned : List Slot
  inputs : List Slot
  weights : List Slot
  originals : List Slot
  biases : List Slot
  indices : List Slot
  dx : Slot
  dw : List Slot
  db : List Slot
  stored : List Slot

end GroupedMetadata
