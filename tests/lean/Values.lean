-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Operator

namespace LinearValues
open TELinear Joint

structure Flags where
  dx : Bool
  dw : Bool
  bias : Bool
  returnB : Bool
  compiling : Bool
  trainB : Bool
  extra : Bool
  fuse : Bool
  overwrite : Bool
  known : Bool
  first : Bool
  present : Bool
  delay : Bool
  fp8 : Bool
  override : Bool
  dequant : Bool
  save : Bool

structure Inputs (m n k : ℕ) where
  x : Mat m k
  w : Mat n k
  b : Vec n
  h : Vec n
  g : Mat m n
  r : Mat m k
  cached : Mat n k

structure Quantizers (m n k : ℕ) where
  input : Mat m k → Mat m k
  weight : Mat n k → Mat n k
  grad : Mat m n → Mat m n

@[ext] structure Result (m n k : ℕ) where
  y : Mat m n
  dx : Option (Mat m k)
  dw : Option (Mat n k)
  main : Mat n k
  bias : Option (Vec n)
  cache : Option (Mat n k)
  returnedX : Option (Mat m k)
  returnedB : Option (Vec n)

variable {m n k : ℕ}

def Flags.reset (c : Flags) := c.overwrite || (c.known && c.first)

def Flags.quantBwd (c : Flags) := c.fp8 && (!c.override || c.dequant)

def workspace (c : Flags) (a : Inputs m n k) (q : Quantizers m n k) :=
  if c.known && c.present && !c.first then a.cached else q.weight a.w

def delta (c : Flags) (a : Inputs m n k) (q : Quantizers m n k) :=
  dW (if c.fp8 && !c.override then q.grad a.g else a.g)
     (if c.quantBwd then q.input a.x else a.x)

def reference (c : Flags) (a : Inputs m n k) (old : Mat n k) (q : Quantizers m n k) :
    Result m n k where
  y := forward (if c.fp8 then q.input a.x else a.x) (if c.fp8 then workspace c a q else a.w)
    (if c.bias && !c.returnB then a.b else 0)
  dx := chose c.dx (dX (if c.fp8 && !c.override then q.grad a.g else a.g)
    (if c.quantBwd then workspace c a q else a.w) + if c.extra then a.r else 0)
  dw := chose (c.dw && !c.fuse) (delta c a q)
  main := if c.dw && c.fuse then
            if c.reset then delta c a q else old + delta c a q
          else old
  bias := chose (c.bias && c.trainB) (if c.returnB then a.h else db a.g)
  returnedX := chose c.extra a.x
  returnedB := chose (c.bias && c.returnB) a.b
  cache := chose (c.fp8 && c.known) (workspace c a q)

end LinearValues
