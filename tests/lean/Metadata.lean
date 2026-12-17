-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Std

namespace LinearMeta

structure Dims where
  s : Nat
  mid : List Nat
  k : Nat
  n : Nat
  g : Nat
  p : Nat
  device : Nat

inductive DType where
  | bf16 | fp16 | fp32 | u8

inductive BufferName where
  | data | transpose | scale_inv

inductive RefName where
  | inp | weight | bias | old | fresh

inductive Quantizer where
  | input | weight | output | gradOutput

structure Layout where
  shape : List Nat
  strides : List Nat

def contiguousStrides : List Nat → List Nat
  | [] => []
  | _ :: rest => (rest.map (max 1)).prod :: contiguousStrides rest

def dense (shape : List Nat) : Layout :=
  ⟨shape, contiguousStrides shape⟩

structure Buffer where
  name : BufferName
  layout : Layout
  dtype : DType
  device : Nat

inductive Slot where
  | absent
  | alias (ref : RefName)
  | plain (layout : Layout) (dtype : DType) (device : Nat)
  | fp8 (shape : List Nat) (logical : DType) (device : Nat) (role : Quantizer)
      (buffers : List Buffer)

structure Result where
  out : Slot
  workspace : Slot
  saveX : Slot
  saveW : Slot
  param : Slot
  bias : Slot
  dw : Slot
  dx : Slot
  db : Slot

end LinearMeta
