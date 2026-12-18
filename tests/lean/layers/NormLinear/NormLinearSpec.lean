-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Operator

namespace NormLinear
open TELinear Joint

structure Flags where
  rms : Bool
  centered : Bool
  fused : Bool
  returnNorm : Bool
  returnInput : Bool
  bias : Bool
  returnB : Bool
  trainB : Bool
  dx : Bool
  dw : Bool

structure Inputs (m n k : ℕ) where
  x : Mat m k
  gamma : Vec k
  beta : Vec k
  eps : ℝ
  w : Mat n k
  b : Vec n
  g : Mat m n
  gn : Mat m k
  gx : Mat m k
  gb : Vec n

structure Stats (m k : ℕ) where
  y : Mat m k
  mean : Vec m
  inv : Vec m

structure Pull (m k : ℕ) where
  dx : Mat m k
  dgamma : Vec k
  dbeta : Vec k

structure Norm (m k : ℕ) where
  fwd : Bool → Bool → ℝ → Mat m k → Vec k → Option (Vec k) → Stats m k
  bwd : Bool → Bool → Mat m k → Mat m k → Option (Vec m) → Vec m → Vec k → Pull m k
  bwdAdd : Bool → Mat m k → Mat m k → Mat m k → Vec m → Vec k → Pull m k

@[ext] structure Result (m n k : ℕ) where
  y : Mat m n
  returnedNorm : Option (Mat m k)
  returnedInput : Option (Mat m k)
  returnedB : Option (Vec n)
  dx : Option (Mat m k)
  dgamma : Vec k
  dbeta : Option (Vec k)
  dw : Option (Mat n k)
  bias : Option (Vec n)

variable {m n k : ℕ}

def FusedContract (u : Norm m k) : Prop :=
  ∀ z g x r s w, u.bwdAdd z g x r s w =
    let p := u.bwd true z g x none s w
    {p with dx := p.dx + r}

def norm (u : Norm m k) (c : Flags) (a : Inputs m n k) :=
  u.fwd c.rms c.centered a.eps a.x a.gamma (chose (!c.rms) a.beta)

def pull (u : Norm m k) (c : Flags) (a : Inputs m n k) (g : Mat m k) :=
  let s := norm u c a
  u.bwd c.rms c.centered g a.x (chose (!c.rms) s.mean) s.inv a.gamma

def reference (u : Norm m k) (c : Flags) (a : Inputs m n k) : Result m n k :=
  let z := (norm u c a).y
  let p := pull u c a (dX a.g a.w + if c.returnNorm then a.gn else 0)
  { y := forward z a.w (if c.bias && !c.returnB then a.b else 0)
    returnedNorm := chose c.returnNorm z
    returnedInput := chose c.returnInput a.x
    returnedB := chose (c.bias && c.returnB) a.b
    dx := chose c.dx (p.dx + if c.returnInput then a.gx else 0)
    dgamma := p.dgamma
    dbeta := chose (!c.rms) p.dbeta
    dw := chose c.dw (dW a.g z)
    bias := chose (c.bias && c.trainB) (if c.returnB then a.gb else db a.g) }

structure Direction (m n k : ℕ) where
  x : Mat m k
  gamma : Vec k
  beta : Vec k
  w : Mat n k
  b : Vec n

def shift (a : Inputs m n k) (v : Direction m n k) (r : ℝ) :=
  {a with x := fun i j => a.x i j + r * v.x i j
          gamma := fun j => a.gamma j + r * v.gamma j
          beta := fun j => a.beta j + r * v.beta j
          w := fun i j => a.w i j + r * v.w i j
          b := fun j => a.b j + r * v.b j}

def inner (x y : Vec k) := ∑ i, x i * y i

def Pull.dot (p : Pull m k) (c : Flags) (v : Direction m n k) :=
  pair p.dx v.x + inner p.dgamma v.gamma + inner ((chose (!c.rms) p.dbeta).getD 0) v.beta

def NormContract (u : Norm m k) (c : Flags) (a : Inputs m n k) (v : Direction m n k) : Prop :=
  ∀ g, HasDerivAt (fun r => pair g (norm u c (shift a v r)).y) ((pull u c a g).dot c v) 0

def loss (a : Inputs m n k) (o : Result m n k) :=
  pair a.g o.y + pair a.gn (o.returnedNorm.getD 0) +
  pair a.gx (o.returnedInput.getD 0) + inner a.gb (o.returnedB.getD 0)

def Result.dot (o : Result m n k) (v : Direction m n k) :=
  pair (o.dx.getD 0) v.x + inner o.dgamma v.gamma + inner (o.dbeta.getD 0) v.beta +
  pair (o.dw.getD 0) v.w + inner (o.bias.getD 0) v.b

end NormLinear
