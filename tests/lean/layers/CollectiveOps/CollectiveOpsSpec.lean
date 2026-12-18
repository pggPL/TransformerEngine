-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.BigOperators.Ring.Finset

namespace CollectiveOps

abbrev Local (R : Type) (p n : ℕ) := Fin p → Fin n → R
abbrev Full (R : Type) (p n : ℕ) := Fin p → Local R p n

structure Network (R : Type) (p n : ℕ) where
  gather : Local R p n → Full R p n
  scatter : Full R p n → Local R p n
  reduce : Local R p n → Local R p n

variable {R : Type} [Semiring R] {p n : ℕ}

structure Contracts (net : Network R p n) : Prop where
  gather (x : Local R p n) (r s : Fin p) (i : Fin n) : net.gather x r s i = x s i
  scatter (x : Full R p n) (s : Fin p) (i : Fin n) : net.scatter x s i = ∑ r, x r s i
  reduce (x : Local R p n) (r : Fin p) (i : Fin n) : net.reduce x r i = ∑ s, x s i

def localPair (a b : Local R p n) := ∑ r, ∑ i, a r i * b r i

def fullPair (a b : Full R p n) := ∑ r, localPair (a r) (b r)

end CollectiveOps
