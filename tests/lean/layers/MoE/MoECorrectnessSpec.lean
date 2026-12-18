-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata

namespace MoE.Check

structure Dims where
  tokens : Nat
  hidden : Nat
  slots : Nat
  experts : Nat
  topK : Nat
  handle : Nat
  device : Nat
  alignment : Nat

structure Tensor where
  shape : List Nat
  strides : List Nat
  dtype : String
  device : Nat

def dense (d : Dims) (dtype : String) (shape : List Nat) : Tensor :=
  ⟨shape, LinearMeta.contiguousStrides shape, dtype, d.device⟩

structure State where
  handle : Tensor
  counts : Tensor
  input : List Nat
  weights : List Nat
  expert : List Nat
  dtype : String
  index : String
  tokens : Nat
  routeTokens : Nat
  topK : Nat
  alignment : Nat

structure Result where
  localTokens : Nat
  out : List Tensor
  state : Option State
  grad : List (Option Tensor)

end MoE.Check
