-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace DPAPublic

structure Init where
  split : Bool
  gqa : Bool
  tp : Bool
  group : Bool
  sp : Bool
  tracker : Bool
  dropout : Bool
  maximum : Bool
  learn : Bool
  fixed : Bool

structure Prepared where
  world : Nat
  groups : Nat
  key : Nat
  value : Nat
  offset : Nat
  registered : Bool
  tracked : Bool
  forked : Bool

structure Invalid where
  badDiv : Bool
  badKind : Bool
  badMask : Bool
  badWindow : Bool
  badDevice : Bool
  badDtype : Bool
  badKV : Bool
  badQK : Bool
  badV : Bool
  badGroups : Bool
  badTHD : Bool
  badOffsets : Bool
  badCap : Bool
  missing : Bool
  unavailable : Bool

structure Change where
  invalidate : Bool
  recipe : Bool
  noise : Bool
  evalMode : Bool
  queryGrad : Bool
  valueGrad : Bool
  noGrad : Bool
  replay : Bool

structure Cache where
  refreshed : Bool
  backward : Bool
  flash : Bool
  dirty : Bool

structure Compile where
  fp8 : Bool
  dpa : Bool
  mha : Bool
  cp : Bool
  replay : Bool
  policies : Bool
  thd : Bool
  missingQ : Bool
  missingKV : Bool
  declared : Bool
  strided : Bool
  shared : Bool
  tracker : Bool
  dropout : Bool

structure Distributed where
  hierarchical : Bool
  cp : Bool
  gather : Bool
  a2a : Bool
  thd : Bool
  left : Bool
  cap : Bool
  scale : Bool
  third : Bool

structure Local where
  world : Nat
  subgroup : Nat
  active : Bool
  q : Nat
  kv : Nat
  diagonal : Bool
  twiceCap : Nat
  eighths : Nat
  layer : Nat

structure Fused where
  missing : Bool
  offload : Bool
  fp8 : Bool
  cp : Bool
  fa2 : Bool
  score : Bool

end DPAPublic
