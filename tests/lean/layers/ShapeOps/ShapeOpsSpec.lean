-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Data.Fintype.BigOperators

namespace ShapeOps

inductive Op where
  | identity | reshape | add | fork
  deriving DecidableEq

structure Config where
  grad : Bool
  inPlace : Bool
  consumed : Bool

abbrev Shape (n : ℕ) := { dims : List ℕ // dims.prod = n }
abbrev Values (n : ℕ) := Fin n → ℝ

structure Tensor (n : ℕ) where
  shape : Shape n
  data : Values n

structure Inputs (n : ℕ) where
  x : Tensor n
  e : Tensor n
  g : Tensor n
  h : Tensor n
  target : Shape n

structure Native (n : ℕ) where
  reshape : Tensor n → Shape n → Tensor n
  add : Tensor n → Tensor n → Tensor n
  addInto : Tensor n → Tensor n → Tensor n

structure Step (n : ℕ) where
  output : Tensor n
  extra : Option (Tensor n)
  dx : Option (Tensor n)
  de : Option (Tensor n)
  saved : Option (Shape n)
  extraAfter : Tensor n
  gradAfter : Tensor n
  aliasesExtra : Bool
  aliasesGrad : Bool

end ShapeOps
