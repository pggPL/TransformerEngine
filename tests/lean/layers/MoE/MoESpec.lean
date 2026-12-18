-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators

noncomputable section
namespace MoE

abbrev Vec (n : ℕ) := Fin n → ℝ

structure Route (m n k e : ℕ) where
  slot : Fin n → Option (Fin m × Fin k)
  counts : Fin e → ℕ

variable {m n k e : ℕ}

def Route.tokens (r : Route m n k e) := fun j => (r.slot j).map Prod.fst
def Route.weights (r : Route m n k e) := fun j => (r.slot j).map Prod.snd

def gather (r : Fin n → Option (Fin m)) (x : Vec m) : Vec n :=
  fun j => (r j).elim 0 x

def scatter (r : Fin n → Option (Fin m)) (g : Vec n) : Vec m :=
  fun i => ∑ j, if r j = some i then g j else 0

def pair (x y : Vec m) := ∑ i, x i * y i

structure Received (m n k e : ℕ) where
  x : Vec n
  w : Vec n
  counts : Fin e → ℕ
  state : Route m n k e

structure Output (m n e : ℕ) where
  x : Vec n
  counts : Fin e → ℕ
  w : Vec n
  y : Vec m

structure Grad (m n k : ℕ) where
  x : Vec m
  w : Vec k
  y : Vec n

structure Ops (m n k e : ℕ) where
  dispatch : Vec m → Vec k → Route m n k e → Received m n k e
  combine : Vec n → Route m n k e → ℕ → Vec m × Route m n k e
  dispatchB : Route m n k e → Vec n → Vec n → Vec m × Vec k
  combineB : Route m n k e → Vec m → Vec n
  bf16 : Vec n → Vec n
  fp32 : Vec n → Vec n

structure Conversion (m n : ℕ) where
  dispatch : Vec m → Vec m
  combineB : Vec m → Vec m
  bf16 : Vec n → Vec n
  fp32 : Vec n → Vec n

structure Contract (o : Ops m n k e) (q : Conversion m n) : Prop where
  dispatch : ∀ x w r, o.dispatch x w r =
    ⟨gather r.tokens (q.dispatch x), gather r.weights w, r.counts, r⟩
  combine : ∀ y r, o.combine y r m = (scatter r.tokens y, r)
  dispatchB : ∀ r u v, o.dispatchB r u v = (scatter r.tokens u, scatter r.weights v)
  combineB : ∀ r g, o.combineB r g = gather r.tokens (q.combineB g)
  bf16 : o.bf16 = q.bf16
  fp32 : o.fp32 = q.fp32

def forward (q : Conversion m n) (r : Route m n k e) (quantY : Bool)
    (x : Vec m) (w : Vec k) (y : Vec n) : Output m n e :=
  ⟨gather r.tokens (q.dispatch x), r.counts, gather r.weights w,
   scatter r.tokens (if quantY then q.bf16 y else y)⟩

def backward (q : Conversion m n) (r : Route m n k e) (quantU : Bool)
    (u : Vec n) (v : Option (Vec n)) (g : Vec m) : Grad m n k :=
  ⟨scatter r.tokens (if quantU then q.bf16 u else u),
   scatter r.weights ((v.map q.fp32).getD 0), gather r.tokens (q.combineB g)⟩

end MoE
