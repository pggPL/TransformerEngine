-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Grouped

namespace GroupedAdmission

inductive Recipe where
  | plain | delayed | current | block | mx | nv | custom
  deriving DecidableEq

inductive Mode where
  | localOnly | row | column | other
  deriving DecidableEq

inductive Override where
  | regular | high | dequant
  deriving DecidableEq

structure Device where
  build : Nat
  runtime : Nat
  cc : Nat
  half : Bool
  recipe : Recipe
  override : Override
  rowAct : Bool
  rowWeight : Bool
  disableRHT : Bool
  e4m3 : Bool
  no4over6 : Bool

structure Request (e : Nat) extends Device where
  k : Nat
  n : Nat
  tp : Nat
  sp : Bool
  mode : Mode
  ubRS : Bool
  ubAG : Bool
  bias : Bool
  ret : Bool
  prefer : Bool
  singleW : Bool
  singleB : Bool
  debug : Bool
  offload : Bool
  calibration : Bool
  splits : List Nat
  cuda : Bool
  quantizedInput : Bool
  train : Fin (e + 1) → Bool
  dx : Bool
  grad : Bool
  save : Bool
  delay : Bool
  fuse : Bool
  first : Bool
  overwrite : Bool
  prior : Bool
  reconstruct : Bool

structure Preallocated where
  shape : Bool
  dtype : Bool
  device : Bool
  dense : Bool
  grad : Bool

end GroupedAdmission
