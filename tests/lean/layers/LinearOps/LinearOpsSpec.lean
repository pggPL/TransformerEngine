-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Operator

namespace LinearOps
open TELinear Joint

structure Flags where
  basic : Bool
  bias : Bool
  fusion : Bool
  dx : Bool
  dw : Bool
  trainB : Bool
  main : Bool
  overwrite : Bool
  fp8 : Bool
  override : Bool
  dequant : Bool

structure Inputs (m n k : ℕ) where
  x : Mat m k
  w : Mat n k
  b : Vec n
  g : Mat m n

structure Quantizers (m n k : ℕ) where
  input : Mat m k → Mat m k
  weight : Mat n k → Mat n k
  grad : Mat m n → Mat m n

@[ext] structure Result (m n k : ℕ) where
  y : Mat m n
  dx : Option (Mat m k)
  dw : Option (Mat n k)
  bias : Option (Vec n)
  main : Mat n k
  marked : Bool
  aliasesMain : Bool
  active : Bool

variable {m n k : ℕ}

def plusBias (y : Mat m n) (b : Vec n) : Mat m n := fun i j => y i j + b j

def Flags.hasBias (c : Flags) := !c.basic && c.bias
def Flags.reuse (c : Flags) := c.fp8 && (!c.override || c.dequant)

def grad (c : Flags) (a : Inputs m n k) (q : Quantizers m n k) :=
  if c.fp8 && !c.override then q.grad a.g else a.g

def delta (c : Flags) (a : Inputs m n k) (q : Quantizers m n k) :=
  dW (grad c a q) (if c.reuse then q.input a.x else a.x)

def reference (c : Flags) (a : Inputs m n k) (q : Quantizers m n k)
    (old : Mat n k) : Result m n k where
  y := forward (if c.fp8 then q.input a.x else a.x) (if c.fp8 then q.weight a.w else a.w)
    (if c.hasBias then a.b else 0)
  dx := chose c.dx (dX (grad c a q) (if c.reuse then q.weight a.w else a.w))
  dw := chose (c.dw && !c.main) (delta c a q)
  bias := chose (c.hasBias && c.trainB) (db a.g)
  main := if c.dw && c.main then
      if c.overwrite then delta c a q else old + delta c a q
    else old
  marked := c.dw && c.main
  aliasesMain := false
  active := c.dx || c.dw || (c.hasBias && c.trainB)

end LinearOps
