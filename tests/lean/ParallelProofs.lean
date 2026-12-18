-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedParallel

namespace ParallelLinear
open Joint TELinear

variable {l m n k : ℕ} (net : Network l m n k) {t : Tex n k} (q : Quant n k)

private theorem plain {s : ℕ} (x : Mat s k) (w : Mat n k) :
    forward x w 0 = mm x (tr w) := by
  funext i j
  simp [forward]

theorem forward_correct (ht : TexContracts t) (d : Mode) (quant b : Bool) (a : Data d l m n k) :
    y net t q d quant b a = expectedY net q d quant b a := by
  cases d <;> cases quant <;> cases b <;>
    simp [y, expectedY, fullX, localY, ht.tn, plain] <;> rfl

theorem dgrad_correct (ht : TexContracts t) (d : Mode) (p : Precision) (extra : Bool)
    (a : Data d l m n k) :
    dx net t q d p extra a = expectedDX net q d p extra a := by
  cases d <;> cases p <;> cases extra <;>
    simp [dx, expectedDX, fullG, localX, ht.nn]

theorem wgrad_correct (ht : TexContracts t) (d : Mode) (p : Precision) (a : Data d l m n k) :
    dw net t q d p a = expectedDW net q d p a := by
  cases d <;> cases p <;> simp [dw, expectedDW, fullX, fullG, ht.nt]

theorem main_grad_correct (ht : TexContracts t) (d : Mode) (p : Precision) (first : Bool)
    (a : Data d l m n k) :
    mainGrad net t q d p first a =
      if first then expectedDW net q d p a else a.old + expectedDW net q d p a := by
  cases d <;> cases p <;> cases first <;>
    simp [mainGrad, expectedDW, fullX, fullG, ht.nt, ht.adds, LinearState.exactOps]

theorem bias_correct (ht : TexContracts t) (d : Mode) (b : Bias) (a : Data d l m n k) :
    bias t d b a = match b with
      | .absent => none
      | .returned => some a.h
      | .fused | .separate => some (db a.g) := by
  cases b <;> simp [bias, ht.reduce]

theorem cache_correct (d : Mode) (enabled : Bool) (a : Data d l m n k) :
    cache q d enabled a = if enabled then some (q.weight a.w) else none := by
  cases enabled <;> rfl

theorem replay_correct (d : Mode) (quant b : Bool) (a : Data d l m n k) :
    initial net t q d quant b a = y net t q d quant b a := by
  cases d <;> cases quant <;> cases b <;> rfl

theorem quantized_boundaries (ht : TexContracts t) (d : Mode) (b extra : Bool)
    (a : Data d l m n k) :
    output net t q d b a = expectedOutput net q d b a ∧
    quantDX net t q d extra a = expectedQuantDX net q d extra a := by
  cases d <;> cases b <;> cases extra <;>
    simp [output, quantDX, expectedOutput, expectedQuantDX, fullX, fullG, localY, localX,
      ht.tn, ht.nn, plain]

theorem fallback_column (ht : TexContracts t) (b : Bool) (a : Data .colSP l m n k) :
    recastY net t q b a =
      forward (q.input (net.gatherX (q.input a.x))) (q.weight a.w) (if b then a.b else 0) ∧
    recastColDW net t q a =
      dW (q.gradCol a.g) (q.inputCol (net.gatherX (q.inputCol a.x))) ∧
    recastFirst net t q b a = recastY net t q b a := by
  cases b <;> simp [recastY, recastColDW, recastFirst, ht.tn, ht.nt]

theorem column_main (ht : TexContracts t) (reset : Bool) (a : Data .colSP l m n k) :
    recastColMain net t q reset a =
      if reset then recastColDW net t q a else a.old + recastColDW net t q a := by
  cases reset <;> simp [recastColMain, recastColDW, ht.adds, LinearState.exactOps]

theorem row_main (ht : TexContracts t) (reset : Bool) (a : Data .rowSP l m n k) :
    recastRowMain net t q reset a =
      if reset then recastRowDW net t q a else a.old + recastRowDW net t q a := by
  cases reset <;> simp [recastRowMain, recastRowDW, ht.adds, LinearState.exactOps]

theorem late_dgrad (ht : TexContracts t) (quant : Bool) (a : Data .rowSP l m n k) :
    lateDX net t q quant a =
      expectedDX net q .rowSP (if quant then .normal else .plain) true a := by
  cases quant <;> simp [lateDX, expectedDX, fullG, localX, ht.nn]

theorem fallback_row (ht : TexContracts t) (extra : Bool) (a : Data .rowSP l m n k) :
    recastDX net t q extra a =
      dX (q.grad (net.gatherG a.g)) (q.weightCol a.w) + (if extra then a.r else 0) ∧
    recastRowDW net t q a = dW (q.gradCol (net.gatherG a.g)) (q.inputCol a.x) := by
  cases extra <;> simp [recastDX, recastRowDW, ht.nn, ht.nt]

variable {p : ℕ} (layout : Fin p × Fin l ≃ Fin m)

def stack {s : ℕ} (parts : Fin p → Mat l s) : Mat m s :=
  fun i => parts (layout.symm i).1 (layout.symm i).2

def shard {s : ℕ} (rank : Fin p) (x : Mat m s) : Mat l s :=
  fun i => x (layout (rank, i))

theorem shard_stack {s : ℕ} (parts : Fin p → Mat l s) (rank : Fin p) :
    shard layout rank (stack layout parts) = parts rank := by
  funext i j
  simp [shard, stack]

theorem stack_shard {s : ℕ} (x : Mat m s) :
    stack layout (fun rank => shard layout rank x) = x := by
  funext i j
  simp [stack, shard]

theorem column_tp (ht : TexContracts t) (parts : Fin p → Data .column l m n k) (rank : Fin p)
    (ar : net.reduceX (dX (parts rank).g (parts rank).w) =
      ∑ i, dX (parts i).g (parts i).w) :
    let a := parts rank
    y net t q .column false true a = forward a.x a.w a.b ∧
    dx net t q .column .plain false a = ∑ i, dX (parts i).g (parts i).w ∧
    dw net t q .column .plain a = dW a.g a.x := by
  simp [forward_correct net q ht, dgrad_correct net q ht, wgrad_correct net q ht,
    expectedY, expectedDX, expectedDW, fullX, fullG, localX, localY, ar]
  rfl

theorem row_tp (ht : TexContracts t) (parts : Fin p → Data .row l m n k) (rank : Fin p)
    (ar : net.reduceY (mm (parts rank).x (tr (parts rank).w)) =
      ∑ i, mm (parts i).x (tr (parts i).w)) :
    let a := parts rank
    y net t q .row false true a = plusBias (∑ i, mm (parts i).x (tr (parts i).w)) a.b ∧
    dx net t q .row .plain false a = dX a.g a.w ∧
    dw net t q .row .plain a = dW a.g a.x := by
  simp [forward_correct net q ht, dgrad_correct net q ht, wgrad_correct net q ht,
    expectedY, expectedDX, expectedDW, fullX, fullG, localX, localY, ar]

theorem column_sp (ht : TexContracts t) (parts : Fin p → Data .colSP l m n k) (rank : Fin p)
    (ag : net.gatherX (parts rank).x = stack layout (fun i => (parts i).x))
    (rs : net.scatterX (dX (parts rank).g (parts rank).w) =
      shard layout rank (∑ i, dX (parts i).g (parts i).w)) :
    let a := parts rank
    let x := stack layout (fun i => (parts i).x)
    y net t q .colSP false true a = forward x a.w a.b ∧
    dx net t q .colSP .plain false a = shard layout rank (∑ i, dX (parts i).g (parts i).w) ∧
    dw net t q .colSP .plain a = dW a.g x := by
  simp [forward_correct net q ht, dgrad_correct net q ht, wgrad_correct net q ht,
    expectedY, expectedDX, expectedDW, fullX, fullG, localX, localY, ag, rs]
  rfl

theorem row_sp (ht : TexContracts t) (parts : Fin p → Data .rowSP l m n k) (rank : Fin p)
    (ag : net.gatherG (parts rank).g = stack layout (fun i => (parts i).g))
    (rs : net.scatterY (mm (parts rank).x (tr (parts rank).w)) =
      shard layout rank (∑ i, mm (parts i).x (tr (parts i).w))) :
    let a := parts rank
    let g := stack layout (fun i => (parts i).g)
    y net t q .rowSP false true a =
      plusBias (shard layout rank (∑ i, mm (parts i).x (tr (parts i).w))) a.b ∧
    dx net t q .rowSP .plain false a = dX g a.w ∧
    dw net t q .rowSP .plain a = dW g a.x := by
  simp [forward_correct net q ht, dgrad_correct net q ht, wgrad_correct net q ht,
    expectedY, expectedDX, expectedDW, fullX, fullG, localX, localY, ag, rs]

#print axioms column_main
#print axioms row_main
#print axioms late_dgrad
#print axioms shard_stack
#print axioms stack_shard
#print axioms main_grad_correct
#print axioms column_tp
#print axioms row_tp
#print axioms column_sp
#print axioms row_sp
#print axioms fallback_column
#print axioms fallback_row
#print axioms forward_correct
#print axioms dgrad_correct
#print axioms wgrad_correct
#print axioms bias_correct
#print axioms cache_correct
#print axioms replay_correct
#print axioms quantized_boundaries
end ParallelLinear
