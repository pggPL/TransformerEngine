-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata
namespace AttentionKV
open LinearMeta

structure Dims where
  b : Nat
  s : Nat
  t : Nat
  heads : Nat
  width : Nat
  dtype : DType
  input : Nat
  current : Nat

inductive Scalar where
  | data (t : DType)
  | i32

structure Tensor where
  layout : Layout
  dtype : Scalar
  device : Nat
  offset : Nat

structure Conversion where
  output : Tensor
  saved : List Tensor
  sizes : List Nat
  grads : List (Option Tensor)

structure Report where
  copy : Option Tensor
  pack : Tensor
  unpack : Tensor
  toPadded : Conversion
  toPacked : Conversion
  fwd : Tensor
  bwd : Tensor
  split : List Tensor
  gradViews : List Tensor

end AttentionKV
