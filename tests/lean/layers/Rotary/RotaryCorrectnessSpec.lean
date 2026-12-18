-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata
namespace RotaryMetadata
open LinearMeta

structure Tensor where
  layout : Layout
  dtype : DType
  device : Nat
  grad : Bool

def tensor (shape : List Nat) (d : Nat) : Tensor := ⟨dense shape, .fp32, d, false⟩

structure Children where
  range : Nat → Nat → Tensor
  scalar : Tensor → Tensor
  view : Tensor → List Nat → Tensor
  outer : Tensor → Tensor → Tensor
  cat : Tensor → Tensor → Tensor
  stack : Tensor → Tensor → Tensor

structure Contract (k : Children) : Prop where
  range : ∀ n d, k.range n d = tensor [n] d
  scalar : ∀ shape d, k.scalar (tensor shape d) = tensor shape d
  view : ∀ shape result d, shape.prod = result.prod →
    k.view (tensor shape d) result = tensor result d
  outer : ∀ n h d, k.outer (tensor [n] d) (tensor [h] d) = tensor [n, h] d
  cat : ∀ n h d, k.cat (tensor [n, h] d) (tensor [n, h] d) = tensor [n, h + h] d
  stack : ∀ n d, k.stack (tensor [n, 1] d) (tensor [n, 1] d) = tensor [n, 1, 2] d

end RotaryMetadata
