-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Mathlib.Algebra.Group.Defs

namespace DPA

inductive Backend where
  | flash | fused | unfused
  deriving DecidableEq

inductive Mask where
  | no_mask | padding | causal | padding_causal | causal_bottom_right
  | padding_causal_bottom_right | arbitrary

inductive TensorMask where
  | absent | shared | separate | arbitrary

inductive Lengths where
  | full (batch len : Nat)
  | shared | query | memory | packedQ | packedKV

structure Config where
  thd : Bool
  seqFirst : Bool
  cross : Bool
  padding : Bool
  causal : Bool
  bottom : Bool
  arbitrary : Bool
  forceLeft : Bool
  windowed : Bool
  cp : Bool
  checkpoint : Bool
  training : Bool
  dropout : Bool

structure Support where
  sm100 : Bool
  sm103 : Bool
  hopper : Bool
  fa2 : Bool
  fa3 : Bool
  fa4 : Bool
  fused : Bool
  unfused : Bool

structure Inputs (α : Type) where
  q : α
  k : α
  v : α
  batch : Nat
  qLen : Nat
  kvLen : Nat

@[ext] structure Request (α : Type) where
  q : α
  k : α
  v : α
  layout : String
  mask : Mask
  tensorMask : TensorMask
  diagonal : Option Bool
  window : Int × Int
  maxQ : Nat
  maxKV : Nat
  cuQ : Lengths
  cuKV : Lengths
  world : Nat

@[ext] structure Call (α : Type) where
  backend : Backend
  replay : Bool
  request : Request α

structure Policy (α : Type) where
  query : Bool
  memory : Bool
  out : α
  dq : α
  dk : α
  dv : α

structure Mixed (α : Type) where
  out : α
  leftDQ : α
  leftDK : α
  leftDV : α
  rightDQ : α
  rightDK : α
  rightDV : α

end DPA
