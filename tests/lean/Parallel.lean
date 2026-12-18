-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Operator

namespace ParallelLinear
open Joint TELinear

inductive Mode where
  | single | column | row | colSP | rowSP
  deriving DecidableEq, Repr

inductive Precision where
  | plain | normal | high | dequant
  deriving DecidableEq, Repr

inductive Bias where
  | absent | returned | fused | separate

abbrev xRows (d : Mode) (l m : ℕ) := match d with | .colSP => l | _ => m
abbrev yRows (d : Mode) (l m : ℕ) := match d with | .rowSP => l | _ => m

structure Data (d : Mode) (l m n k : ℕ) where
  x : Mat (xRows d l m) k
  w : Mat n k
  b : Vec n
  g : Mat (yRows d l m) n
  r : Mat (xRows d l m) k
  h : Vec n
  old : Mat n k

structure Quant (n k : ℕ) where
  input : ∀ {s}, Mat s k → Mat s k
  inputCol : ∀ {s}, Mat s k → Mat s k
  weight : Mat n k → Mat n k
  weightCol : Mat n k → Mat n k
  grad : ∀ {s}, Mat s n → Mat s n
  gradCol : ∀ {s}, Mat s n → Mat s n
  output : ∀ {s}, Mat s n → Mat s n
  dx : ∀ {s}, Mat s k → Mat s k

structure Network (l m n k : ℕ) where
  gatherX : Mat l k → Mat m k
  gatherG : Mat l n → Mat m n
  reduceY : Mat m n → Mat m n
  reduceX : Mat m k → Mat m k
  scatterY : Mat m n → Mat l n
  scatterX : Mat m k → Mat l k

variable {l m n k : ℕ} (net : Network l m n k) (q : Quant n k)

def plusBias {s : ℕ} (y : Mat s n) (b : Vec n) : Mat s n := fun i j => y i j + b j

def fullX (d : Mode) : Mat (xRows d l m) k → Mat m k :=
  match d with
  | .colSP => net.gatherX
  | .single | .column | .row | .rowSP => id

def fullG (d : Mode) : Mat (yRows d l m) n → Mat m n :=
  match d with
  | .rowSP => net.gatherG
  | .single | .column | .row | .colSP => id

def localY (d : Mode) : Mat m n → Mat (yRows d l m) n :=
  match d with
  | .rowSP => net.scatterY
  | .row => net.reduceY
  | .single | .column | .colSP => id

def localX (d : Mode) : Mat m k → Mat (xRows d l m) k :=
  match d with
  | .colSP => net.scatterX
  | .column => net.reduceX
  | .single | .row | .rowSP => id

def expectedY (d : Mode) (quant bias : Bool) (a : Data d l m n k) :=
  let x := fullX net d (if quant then q.input a.x else a.x)
  let w := if quant then q.weight a.w else a.w
  let y := localY net d (mm x (tr w))
  if bias then plusBias y a.b else y

def expectedDX (d : Mode) (p : Precision) (extra : Bool) (a : Data d l m n k) :=
  let w := match p with
    | .plain | .high => a.w
    | .normal => q.weightCol a.w
    | .dequant => q.weight a.w
  let g := fullG net d (if p = .normal then q.grad a.g else a.g)
  let dx := localX net d (dX g w)
  if extra then dx + a.r else dx

def expectedDW (d : Mode) (p : Precision) (a : Data d l m n k) :=
  let x := match p with
    | .plain | .high => a.x
    | .normal => q.inputCol a.x
    | .dequant => q.input a.x
  let g := if p = .normal then q.gradCol a.g else a.g
  dW (fullG net d g) (fullX net d x)

def expectedOutput (d : Mode) (b : Bool) (a : Data d l m n k) :=
  let x := fullX net d (q.input a.x)
  let w := q.weight a.w
  if d == .row || d == .rowSP then
    let y := localY net d (q.output (mm x (tr w)))
    if b then plusBias y a.b else y
  else localY net d (q.output (forward x w (if b then a.b else 0)))

def expectedQuantDX (d : Mode) (extra : Bool) (a : Data d l m n k) :=
  let g := fullG net d (q.grad a.g)
  localX net d (q.dx (dX g (q.weightCol a.w))) + if extra then a.r else 0

end ParallelLinear
