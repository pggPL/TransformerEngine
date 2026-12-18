-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Parallel

namespace LinearOpsDist
open TELinear Joint ParallelLinear

inductive Route where
  | basic | linear | biased
  deriving DecidableEq

structure Result (d : Mode) (l m n k : ℕ) where
  y : Mat (yRows d l m) n
  dx : Mat (xRows d l m) k
  dw : Mat n k
  bias : Option (Vec n)

variable {l m n k : ℕ}

def reference (net : Network l m n k) (q : Quant n k) (d : Mode) (r : Route)
    (p : Precision) (a : Data d l m n k) : Result d l m n k :=
  let hasBias := r == .biased
  let x := fullX net d (if p = .plain then a.x else q.input a.x)
  let w := if p = .plain then a.w else q.weight a.w
  let g := fullG net d a.g
  let dy := if p = .normal then
      if r = .basic then fullG net d (q.grad a.g) else q.grad g
    else g
  let gradX := fullX net d
    (if p = .normal ∨ (p = .dequant ∧ d ≠ .colSP) then q.input a.x else a.x)
  let gradW := if p = .normal ∨ p = .dequant then q.weight a.w else a.w
  ⟨localY net d (forward x w (if hasBias then a.b else 0)), localX net d (dX dy gradW),
    dW dy gradX, if hasBias then some (db g) else none⟩

end LinearOpsDist
