-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Registration

inductive Op where
  | linear | layernorm_linear | layernorm_mlp | fused_attn

structure Trace where
  outputs : List Nat
  setupOutputs : List Nat
  setupSaved : List Nat
  backwardArgs : List (String × Nat)
  inputGradients : List (String × Nat)

end Registration
