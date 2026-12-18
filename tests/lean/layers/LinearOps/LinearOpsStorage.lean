-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsStorage

namespace LinearOpsStorage

theorem reuse_iff (c : Input) :
    canReuse c = preserved c ∧
    (canReuse c = false ↔ c.grad ∧ c.dw ∧ c.precision = .normal ∧ ¬c.nonTN ∧ c.mode ≠ .colSP) := by
  constructor
  · rfl
  · simp [canReuse]
    grind

theorem localTN :
    canReuse ⟨.single, .normal, true, false, false, true, true, false, false⟩ = false := rfl

def writes (c : FSDP) := c.main && c.dw && c.grad

def destination (c : FSDP) := if c.sharded then c.new else c.old

def updated (c : FSDP) : Update :=
  if writes c && destination c then
    if c.overwrite then .replaced else .added
  else .untouched

theorem main_grad (c : FSDP) :
    fetched c = (c.sharded && writes c) ∧
    rejected c = (writes c && !destination c) ∧
    marked c = (writes c && destination c && !c.overwrite) ∧
    initial c = (if c.sharded then .untouched else updated c) ∧
    fresh c = (if c.sharded then updated c else .untouched) := by
  simp [fetched, writes, rejected, destination, marked, initial, fresh, updated]
  grind

theorem initialization (c : Init) :
    immediate c = (if c.deferred then 0 else 1) ∧ tracked c = c.tracker ∧
    isFP8 c = c.quantized ∧ transposed c = (c.quantized && c.grad && !c.nonTN) ∧
    (unavailable c = true ↔ c.quantized ∧ c.lost) ∧ reused c ∧
    preallocs c = (if c.quantized then 1 else 2) ∧
    rows c = (if c.mode = .column ∨ c.mode = .colSP then 12 else 24) ∧
    columns c = (if c.mode = .row ∨ c.mode = .rowSP then 8 else 16) := by
  cases h : c.mode <;>
    simp [h, immediate, tracked, isFP8, transposed, unavailable, reused, preallocs, rows, columns] <;>
    grind

namespace Packed
open LinearMeta

deriving instance DecidableEq for RefName

theorem metadata (c : Config) (d : Dims) : real c d = fake c d := by rfl

def alias (ref : RefName) : Slot → Bool
  | .alias name => decide (name = ref)
  | _ => false

def original (c : Config) := decide (c.recipe = .plain ∨ c.recipe = .high)

set_option maxHeartbeats 1500000 in
theorem saved (c : Config) (d : Dims) :
    alias .inp (real c d).savedX =
      (decide (c.grad = .weight ∨ c.grad = .both) &&
       (c.packedX || original c || decide (c.mode = .colSP))) ∧
    alias .weight (real c d).savedW =
      (decide (c.grad ≠ .disabled ∧ c.grad ≠ .bias) && (c.packedW || original c)) := by
  rcases c with ⟨g,p,m,_,x,w,h⟩
  constructor
  · cases g <;> first | rfl | cases p <;> cases m <;> cases x <;> cases h <;> rfl
  · cases g <;> first | rfl | cases p <;> cases w <;> cases h <;> rfl

#print axioms metadata
#print axioms saved
end Packed
#print axioms reuse_iff
#print axioms localTN
#print axioms main_grad
#print axioms initialization
end LinearOpsStorage
