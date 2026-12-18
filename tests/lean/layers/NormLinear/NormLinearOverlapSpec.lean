-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormLinearCorrectnessSpec

namespace NormLinearOverlap
open NormLinearChecked NormLinearChecked.Parallel NormMeta TELinear Joint

structure Request where
  rms : Bool
  returnNorm : Bool
  fp8 : Bool
  dw : Bool
  ag : Bool
  rsD : Bool
  bulkD : Bool
  bulkW : Bool
  mp : Bool

inductive Launch where
  | nccl | dgrad | wgrad
  deriving DecidableEq

inductive Gather where
  | nccl | fused | bulk

structure Products (p m n k : Nat) where
  tn : Rank p n k → Rank p (m*p) k → Option Unit → Rank p (m*p) n
  nn : Rank p n k → Rank p (m*p) n → Option Unit → Rank p (m*p) k
  nt : Rank p (m*p) k → Rank p (m*p) n → Rank p n k

structure Network (p m k : Nat) where
  gatherX : Rank p m k → Rank p (m*p) k
  scatterX : Rank p (m*p) k → Rank p m k
  chunk : Rank p (m*p) k → Rank p m k

structure Quant (p m n k : Nat) where
  input : Rank p m k → Rank p m k
  weight : Rank p n k → Rank p n k
  grad : Rank p (m*p) n → Rank p (m*p) n

@[ext] structure Output (p m n k : Nat) where
  y : Rank p (m*p) n
  z : Option (Rank p m k)
  dz : Rank p m k
  dx : Rank p m k
  dw : Option (Rank p n k)

@[ext] structure Projection (p m n k : Nat) where
  y : Rank p (m*p) n
  dx : Rank p m k
  dw : Option (Rank p n k)

variable {m n k p : Nat}

def products (t : Tex n k) : Products p m n k :=
  ⟨fun w x _ => project t w x, fun w g _ => inputGrad t w g, weightGrad t⟩

def network (e : Order p m) : Network p m k :=
  ⟨gather e, scatter e, fun x i j => x i (e (i,j))⟩

def missing (c : Request) := c.bulkW && !c.rsD && !c.mp && !c.dw

def pieces (q : Quant p m n k) (c : Request) (a : Inputs p m n k (m*p)) :=
  let w := if c.fp8 then q.weight a.w else a.w
  let g := if c.fp8 then q.grad a.g else a.g
  fun i => dX (g i) (w i)

def reference (q : Quant p m n k) (c : Request) (a : Inputs p m n k (m*p)) :
    Output p m n k :=
  let x := if c.fp8 then q.input a.z else a.z
  let z := fun j => x (a.order.symm j).1 (a.order.symm j).2
  let w := if c.fp8 then q.weight a.w else a.w
  let g := if c.fp8 then q.grad a.g else a.g
  let part := fun i j => ∑ r, dX (g r) (w r) (a.order (i,j))
  let grad := part + if c.returnNorm then a.h else 0
  ⟨fun i => forward z (w i) 0, chose c.returnNorm a.z, grad, a.pull grad,
   chose c.dw (fun i => dW (g i) z)⟩

end NormLinearOverlap
