-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory

namespace DPAMemory

inductive Backend where
  | flash | fused | unfused
  deriving DecidableEq

inductive Lengths where
  | supplied | sameKey | twoKeys | sharedMask | twoMasks

structure Route where
  backend : Backend
  replay : Bool
  lengths : Lengths

structure Config where
  thd : Bool
  padding : Bool
  cross : Bool
  checkpoint : Bool
  warm : Bool

structure Memory where
  ambient : Nat
  batch : Nat
  queryTokens : Nat
  memoryTokens : Nat
  maskQ : Nat
  maskKV : Nat
  reduceTemp : Nat
  scanTemp : Nat

def Memory.offsets (m : Memory) := 4 * (m.batch + 1)

def Memory.output (m : Memory) := m.queryTokens * 8 * 64 * 2

def Memory.qkv (m : Memory) := m.output + 2 * (m.memoryTokens * 4 * 64 * 2)

structure Kernel where
  saved : Nat
  retainsLengths : Bool
  forwardTemp : Nat
  checkpointState : Nat
  noGradTemp : Nat
  backwardTemp : Nat

end DPAMemory
