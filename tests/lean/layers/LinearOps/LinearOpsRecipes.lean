-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsRecipes

namespace LinearOpsBlocks
open LinearMeta

theorem metadata (c : Config) (d : Dims) : real c d = fake c d := by rfl

inductive Storage where
  | none
  | original (ref : RefName)
  | fresh (role : Quantizer) (column : Bool)
  | unexpected

def classify : Slot → Storage
  | .absent => .none
  | .alias ref => .original ref
  | .quantized _ _ _ _ role (⟨.rowwise_data, _, _, _⟩ :: _) => .fresh role false
  | .quantized _ _ _ _ role (⟨.columnwise_data, _, _, _⟩ :: _) => .fresh role true
  | _ => .unexpected

def expectedX (c : Config) : Storage :=
  if c.grad = .weight ∨ c.grad = .both then
    if c.mode = .colSP ∨ c.recipe = .high then .original .inp
    else .fresh .input (decide (c.recipe = .normal))
  else .none

def expectedW (c : Config) : Storage :=
  if c.grad = .disabled ∨ c.grad = .bias then .none
  else if c.recipe = .high then .original .weight
  else .fresh .weight (decide (c.recipe = .normal))

set_option maxHeartbeats 1500000 in
theorem saved (c : Config) (d : Dims) :
    classify (real c d).savedX = expectedX c ∧
    classify (real c d).savedW = expectedW c := by
  rcases c with ⟨g,p,m,_,a,q⟩
  constructor
  · cases g <;> first | rfl | cases p <;> cases m <;> first | rfl | cases a <;> cases q <;> rfl
  · cases g <;> first | rfl | cases p <;> first | rfl | cases a <;> cases q <;> rfl

#print axioms metadata
#print axioms saved
end LinearOpsBlocks
