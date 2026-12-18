-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ParallelProofs
import CheckedBlocks
import Admission

namespace ParallelLinear
open Joint TELinear

set_option maxHeartbeats 4000000 in
set_option maxRecDepth 12288 in
theorem coverage : checkedBlocks = blocks := by rfl

def LinearConfig.quant (c : LinearConfig) := c.recipe != .plain && c.recipe != .identity
def LinearConfig.recast (c : LinearConfig) := c.recipe == .mx4 || c.recipe == .hybrid
def LinearConfig.useBias (c : LinearConfig) := c.bias == .use || c.bias == .frozen
def LinearConfig.returnBias (c : LinearConfig) :=
  c.bias == .returnB || c.bias == .returnFrozen
def LinearConfig.cache (c : LinearConfig) := c.quant && c.micro != .off && c.sharding != .fsdp2
def LinearConfig.inference (c : LinearConfig) := c.request == .output || c.request == .inference
def LinearConfig.quantDX (c : LinearConfig) := c.request == .quantDX || c.request == .quantBoth
def LinearConfig.dx (c : LinearConfig) := c.request == .both || c.request == .dx || c.quantDX
def LinearConfig.dw (c : LinearConfig) := c.request.needsWeight
def LinearConfig.fuse (c : LinearConfig) := c.write != .direct && c.write != .delayed
def LinearConfig.reset (c : LinearConfig) :=
  c.micro == .first || c.micro == .refresh ||
  c.write == .overwrite || c.write == .delayedOverwrite
def LinearConfig.late (c : LinearConfig) :=
  c.extra && (c.overlap == .agD || c.overlap == .rsFagD)

structure Values (d : Mode) (l m n k : ℕ) where
  out : Mat (yRows d l m) n
  first : Option (Mat (yRows d l m) n)
  returnedX : Option (Mat (xRows d l m) k)
  returnedB : Option (Vec n)
  inputGrad : Option (Mat (xRows d l m) k)
  weightGrad : Option (Mat n k)
  main : Mat n k
  biasGrad : Option (Vec n)
  workspace : Option (Mat n k)

variable {l m n k : ℕ} (net : Network l m n k) (t : Tex n k) (q : Quant n k)

private def out (recast quant b original : Bool) (d : Mode) (a : Data d l m n k) : Mat (yRows d l m) n :=
  match d with
  | .colSP => if recast then
      if original then recastFirst net t q b a else recastY net t q b a
    else if original then initial net t q .colSP quant b a else y net t q .colSP quant b a
  | d => if original then initial net t q d quant b a else y net t q d quant b a

private def inputGrad (recast extra late : Bool) (p : Precision) (d : Mode)
    (a : Data d l m n k) : Mat (xRows d l m) k :=
  match d with
  | .rowSP =>
    if recast && p == .normal then recastDX net t q extra a
    else if late && extra && (p == .normal || p == .plain) then lateDX net t q (p == .normal) a
    else dx net t q .rowSP p extra a
  | d => dx net t q d p extra a

private def weightGrad (recast main reset : Bool) (p : Precision) (d : Mode)
    (a : Data d l m n k) : Mat n k :=
  let regular := if main then mainGrad net t q d p reset a else dw net t q d p a
  if recast && p == .normal then
    match d with
    | .colSP => if main then recastColMain net t q reset a else recastColDW net t q a
    | .rowSP => if main then recastRowMain net t q reset a else recastRowDW net t q a
    | _ => regular
  else regular

private def targetY (recast quant b : Bool) (d : Mode) (a : Data d l m n k) : Mat (yRows d l m) n :=
  match d with
  | .colSP => if recast then
      forward (q.input (net.gatherX (q.input a.x))) (q.weight a.w) (if b then a.b else 0)
    else expectedY net q .colSP quant b a
  | d => expectedY net q d quant b a

private def targetDX (recast extra : Bool) (p : Precision) (d : Mode)
    (a : Data d l m n k) : Mat (xRows d l m) k :=
  match d with
  | .rowSP => if recast && p == .normal then
      dX (q.grad (net.gatherG a.g)) (q.weightCol a.w) + (if extra then a.r else 0)
    else expectedDX net q .rowSP p extra a
  | d => expectedDX net q d p extra a

private def targetDW (recast : Bool) (p : Precision) (d : Mode) (a : Data d l m n k) :=
  let regular := expectedDW net q d p a
  if recast && p == .normal then
    match d with
    | .colSP => dW (q.gradCol a.g) (q.inputCol (net.gatherX (q.inputCol a.x)))
    | .rowSP => dW (q.gradCol (net.gatherG a.g)) (q.inputCol a.x)
    | _ => regular
  else regular

variable {t}

private theorem output_eq (ht : TexContracts t) (r quant b first : Bool) (d : Mode)
    (a : Data d l m n k) :
    out net t q r quant b first d a = targetY net q r quant b d a := by
  cases d <;> simp [out, targetY, replay_correct, forward_correct net q ht]
  rw [(fallback_column net q ht b a).2.2, (fallback_column net q ht b a).1]
  simp

private theorem input_eq (ht : TexContracts t) (r extra late : Bool) (p : Precision)
    (d : Mode) (a : Data d l m n k) :
    inputGrad net t q r extra late p d a = targetDX net q r extra p d a := by
  cases d <;> simp [inputGrad, targetDX, dgrad_correct net q ht]
  cases p <;> cases extra <;>
    simp [late_dgrad net q ht, (fallback_row net q ht _ a).1]

private theorem weight_eq (ht : TexContracts t) (r main reset : Bool) (p : Precision)
    (d : Mode) (a : Data d l m n k) :
    weightGrad net t q r main reset p d a =
      if main && !reset then a.old + targetDW net q r p d a else targetDW net q r p d a := by
  cases d <;> cases main <;> cases reset <;>
    simp [weightGrad, targetDW, main_grad_correct net q ht, wgrad_correct net q ht,
      column_main net q ht, row_main net q ht,
      (fallback_column net q ht true _).2.1, (fallback_row net q ht true _).2] <;> split <;> rfl

def extracted (t : Tex n k) (c : LinearConfig) (separate : Bool)
    (a : Data c.mode l m n k) : Values c.mode l m n k where
  out := if c.request == .output then output net t q c.mode c.useBias a
         else out net t q c.recast c.quant c.useBias false c.mode a
  first := chose (c.replay != .off) (out net t q c.recast c.quant c.useBias true c.mode a)
  returnedX := chose c.extra a.x
  returnedB := chose c.returnBias a.b
  inputGrad := chose c.dx (if c.quantDX then quantDX net t q c.mode c.extra a
                           else inputGrad net t q c.recast c.extra c.late c.precision c.mode a)
  weightGrad := chose (c.dw && !c.fuse) (weightGrad net t q c.recast false c.reset c.precision c.mode a)
  main := if c.dw && c.fuse then weightGrad net t q c.recast true c.reset c.precision c.mode a
          else a.old
  biasGrad := if c.inference then none else bias t c.mode (match c.bias with
    | .use => if separate then .separate else .fused
    | .returnB => .returned
    | _ => .absent) a
  workspace := cache q c.mode c.cache a

def specification (c : LinearConfig) (a : Data c.mode l m n k) : Values c.mode l m n k :=
  let y := targetY net q c.recast c.quant c.useBias c.mode a
  let dx := if c.quantDX then expectedQuantDX net q c.mode c.extra a
            else targetDX net q c.recast c.extra c.precision c.mode a
  let delta := targetDW net q c.recast c.precision c.mode a
  { out := if c.request == .output then expectedOutput net q c.mode c.useBias a else y
    first := if c.replay == .off then none else some y
    returnedX := if c.extra then some a.x else none
    returnedB := if c.returnBias then some a.b else none
    inputGrad := if c.dx then some dx else none
    weightGrad := if c.dw && !c.fuse then some delta else none
    main := if c.dw && c.fuse then (if c.reset then delta else a.old + delta) else a.old
    biasGrad := if c.inference then none else match c.bias with
      | .use => some (db a.g)
      | .returnB => some a.h
      | _ => none
    workspace := if c.cache then some (q.weight a.w) else none }

theorem linear_correct (ht : TexContracts t) (c : LinearConfig) (valid : ValidConfig c)
    (separate : Bool) (a : Data c.mode l m n k) :
    (∃ b ∈ checkedBlocks, b.covers c) ∧ extracted net q t c separate a = specification net q c a := by
  refine ⟨coverage.symm ▸ valid, ?_⟩
  have h := quantized_boundaries net q ht c.mode c.useBias c.extra a
  simp only [extracted, specification, h.1, h.2, output_eq net q ht, input_eq net q ht, weight_eq net q ht,
    bias_correct ht, cache_correct, chose]
  cases c.bias <;> cases separate <;> cases c.reset <;> cases c.replay <;> rfl

theorem python_linear_correct (ht : TexContracts t) (c : LinearConfig)
    (scope : ModelScope c) (accepted : PythonAccepts c)
    (separate : Bool) (a : Data c.mode l m n k) :
    (∃ b ∈ checkedBlocks, b.covers c) ∧ extracted net q t c separate a = specification net q c a :=
  linear_correct net q ht c ((valid_iff_python c).mpr ⟨scope, accepted⟩) separate a

#print axioms python_linear_correct
#print axioms coverage
#print axioms linear_correct
end ParallelLinear
