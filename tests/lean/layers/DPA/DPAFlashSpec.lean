-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Flash

structure Flags where
  thd : Bool
  batch : Bool
  v4 : Bool
  v3 : Bool
  holes : Bool
  padding : Bool
  causal : Bool
  cross : Bool
  training : Bool
  compiling : Bool
  dropout : Bool
  cap : Bool

inductive Role
  | q | kv

structure Triple (T : Type) where
  q : T
  k : T
  v : T

structure Ops (T : Type) where
  pack : Role → T → T
  unpack : Role → T → T
  clear : Role → T → T
  run : Triple T → T
  pull : Triple T → T → Triple T

def Flags.packed (c : Flags) := c.padding && !c.thd
def Flags.masked (c : Flags) := c.thd && (c.v3 || c.v4) && c.holes
def Flags.memory (c : Flags) : Role := if c.cross then .kv else .q

end Flash
