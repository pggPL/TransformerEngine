-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Filters

structure Features where
  hopper : Bool
  native : Bool
  holes : Bool
  dropout : Bool
  maximum : Bool
  sink : Bool
  cap : Bool
  split : Bool

structure Precision where
  large : Bool
  hopper : Bool
  thd : Bool
  deterministic : Bool
  backward : Bool
  sink : Bool

structure Hardware where
  sm12 : Bool
  blackwell : Bool
  native : Bool
  mha : Bool
  defect : Bool
  thd : Bool
  maximum : Bool
  sink : Bool

structure Formats where
  thd : Bool
  prequantized : Bool
  plainOut : Bool

inductive Recipe where
  | delayed | current | mx | block | nv4
  deriving BEq

inductive DType where
  | e4 | e5 | bf16

inductive Mode where
  | scalar | block

structure Probe where
  qkv : DType
  output : DType
  gradient : DType
  dx : DType
  scaling : Mode
  transpose : Bool
  blockInverse : Bool

structure Decision where
  flash : Bool
  fused : Bool
  unfused : Bool
  version : Nat
  selectedFlash : Bool
  selectedFused : Bool
  selectedUnfused : Bool

end Filters
