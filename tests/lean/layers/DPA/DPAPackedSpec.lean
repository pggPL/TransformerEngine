-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace PackedDPA

structure Inputs where
  query : Bool
  key : Bool
  value : Bool
  qkv : Bool
  kv : Bool
  inference : Bool
  wrongAxis : Bool
  wrongRank : Bool
  wrongCount : Bool
  wrongStep : Bool
  thd : Bool
  inner : Bool

structure Buffers where
  qkv : Bool
  inner : Bool
  thd : Bool
  differentStorage : Bool
  differentStride : Bool
  shifted : Bool

inductive Join where
  | copy (lanes : List Nat)
  | view (stride : Nat)
  deriving DecidableEq

end PackedDPA
