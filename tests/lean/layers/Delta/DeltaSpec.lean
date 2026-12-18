-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Delta

inductive Variant where | gdn | gdn2 | gdp | kda
inductive Layout where | thd | bshd | sbhd

structure Shape where
  length : Nat
  house : Nat
  width : Nat

abbrev Tensor (α : Type) := List Nat → α
abbrev Result (α : Type) := Tensor α × Option (Tensor α)
abbrev Metadata (μ : Type) := String → Option μ

structure Request (α μ : Type) where
  op : Variant
  layout : Layout
  tensors : List (Tensor α)
  extra : List (Option μ)
  keywords : List (String × Option μ)
  final : Bool

abbrev Kernel (α μ : Type) := Request α μ → Tensor α × Tensor α
abbrev Checkpoint (α μ : Type) := List (Option μ) → Result α → Result α

variable {α : Type} [Inhabited α]

def swap (x : Tensor α) : Tensor α
  | i :: j :: ds => x (j :: i :: ds)
  | _ => default

def merge (n : Nat) (x : Tensor α) : Tensor α
  | i :: ds => x (i / n :: i % n :: ds)
  | _ => default

def flatten (s : Shape) (y : Tensor α) : Tensor α
  | [t, j] => y [t, j / s.width, j % s.width]
  | _ => default

def dense (s : Shape) (y : Tensor α) : Tensor α
  | [b, t, j] => y [b * s.length + t, j / s.width, j % s.width]
  | _ => default

end Delta
