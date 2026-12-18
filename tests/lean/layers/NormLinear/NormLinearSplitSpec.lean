-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormLinearCorrectnessSpec

namespace NormLinearSplit
open TELinear

abbrev Matrix16 := Mat 16 16

structure Request where
  norm : Bool
  fp8 : Bool
  split : Bool
  copied : Bool
  left : Bool
  right : Bool
  fuse : Bool
  delay : Bool
  first : Bool
  prior : Bool

@[ext] structure Outcome where
  shared : Bool
  missing : Bool
  left : Option Matrix16
  right : Option Matrix16
  main : Matrix16
  queued : Bool

def cut (lo hi : ℕ) (g : Matrix16) : Matrix16 :=
  fun i => if lo ≤ i.val ∧ i.val < hi then g i else 0

end NormLinearSplit
