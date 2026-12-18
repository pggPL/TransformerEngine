-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormMLP
import NormCorrectnessSupport

namespace NormMLP.Quantized
open Joint TELinear NormMeta

structure Profile where
  rms : Bool
  gate : Bool
  aux : Bool
  bias : Bool
  dw1 : Bool
  dw2 : Bool

def Profile.act (c : Profile) : Activation := if c.gate then .swiglu else .relu

structure Cache where
  sharded : Bool
  known : Bool
  first : Bool
  present1 : Bool
  present2 : Bool
  train : Bool
  w32 : Bool
  x32 : Bool
  nonTN : Bool

structure Operands (A B : Type) where
  weight1 : A
  weight2 : B
  dgrad1 : Option A
  dgrad2 : Option B
  cache1 : Option A
  cache2 : Option B

structure Quantizers (m k n h : ℕ) where
  x1 : Mat m k → Mat m k
  x2 : Mat m h → Mat m h
  w1 : Mat n k → Mat n k
  w2 : Mat k h → Mat k h
  g1 : Mat m n → Mat m n
  g2 : Mat m k → Mat m k

structure Values (m k n h : ℕ) where
  y : Mat m k
  norm : Option (Mat m k)
  dx : Option (Mat m k)
  gamma : Option (Vec k)
  beta : Option (Vec k)
  w1 : Option (Mat n k)
  b1 : Option (Vec n)
  w2 : Option (Mat k h)
  b2 : Option (Vec k)

end NormMLP.Quantized
