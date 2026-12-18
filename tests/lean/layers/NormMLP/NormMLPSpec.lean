-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Operator

namespace NormMLP
open Joint TELinear

inductive Activation where
  | gelu | geglu | glu | qgelu | qgeglu | relu | reglu | srelu | sreglu | silu
  | swiglu | clamped_swiglu

inductive Bias where
  | off | applied | returned
  deriving DecidableEq

structure Config where
  act : Activation
  rms : Bool
  centered : Bool
  checkpoint : Bool
  biasGelu : Bool
  bias : Bias
  aux : Bool
  dw₁ : Bool
  dw₂ : Bool

structure Inputs (m k n h : ℕ) where
  x : Mat m k
  gamma : Vec k
  beta : Vec k
  eps : ℝ
  w₁ : Mat n k
  b₁ : Vec n
  w₂ : Mat k h
  b₂ : Vec k
  g : Mat m k
  residual : Mat m k
  gb : Vec k

structure Stats (m k : ℕ) where
  y : Mat m k
  mean : Vec m
  inv : Vec m

structure Grad (m k : ℕ) where
  dx : Mat m k
  dgamma : Vec k
  dbeta : Vec k

structure Layers (m k n h : ℕ) where
  norm : Bool → Bool → ℝ → Mat m k → Vec k → Option (Vec k) → Stats m k
  normBack : Bool → Bool → Mat m k → Mat m k → Option (Vec m) → Vec m → Vec k → Grad m k
  act : Activation → Mat m n → Mat m h
  actBack : Activation → Mat m h → Mat m n → Mat m n

@[ext] structure Result (m k n h : ℕ) where
  y : Mat m k
  returnedB : Option (Vec k)
  returnedNorm : Option (Mat m k)
  dx : Mat m k
  dgamma : Vec k
  dbeta : Option (Vec k)
  dw₁ : Option (Mat n k)
  db₁ : Option (Vec n)
  dw₂ : Option (Mat k h)
  db₂ : Option (Vec k)

variable {m k n h : ℕ}

def plusBias (y : Mat m n) (b : Vec n) : Mat m n := fun i j => y i j + b j

def normalize (p : Layers m k n h) (c : Config) (a : Inputs m k n h) :=
  p.norm c.rms c.centered a.eps a.x a.gamma (if c.rms then none else some a.beta)

def preAct (p : Layers m k n h) (c : Config) (a : Inputs m k n h) :=
  forward (normalize p c a).y a.w₁ (if c.bias = .off then 0 else a.b₁)

def reference (p : Layers m k n h) (c : Config) (a : Inputs m k n h) : Result m k n h :=
  let s := normalize p c a
  let z := preAct p c a
  let v := p.act c.act z
  let dz := p.actBack c.act (dX a.g a.w₂) z
  let dn := dX dz a.w₁ + if c.aux then a.residual else 0
  let r := p.normBack c.rms c.centered dn a.x (if c.rms then none else some s.mean) s.inv a.gamma
  { y := forward v a.w₂ (if c.bias = .applied then a.b₂ else 0)
    returnedB := if c.bias = .returned then some a.b₂ else none
    returnedNorm := if c.aux then some s.y else none
    dx := r.dx
    dgamma := r.dgamma
    dbeta := if c.rms then none else some r.dbeta
    dw₁ := if c.dw₁ then some (dW dz s.y) else none
    db₁ := if c.bias = .off then none else some (db dz)
    dw₂ := if c.dw₂ then some (dW a.g v) else none
    db₂ := match c.bias with
      | .off => none
      | .applied => some (db a.g)
      | .returned => some a.gb }

end NormMLP
