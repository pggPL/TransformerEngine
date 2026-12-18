-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedQuantized

namespace GroupedQuantized
open TEGrouped

variable {X Y W : Type}

def cols (c : Flags) := c.dx && !c.high && !c.dequant

def reuse (c : Flags) := c.cache && !c.first && c.present && (c.columns || !cols c)

def weight (q : Quantizers X Y W) (c : Flags) (a : Args X Y W) :=
  if reuse c then a.cached else q.w a.w

def backwardWeight (q : Quantizers X Y W) (c : Flags) (a : Args X Y W) :=
  if c.high then a.w else if c.dequant then q.dequantw (weight q c a) else weight q c a

def backwardInput (q : Quantizers X Y W) (c : Flags) (a : Args X Y W) :=
  if c.high then a.x else if c.dequant then q.dequantx (q.x a.x) else q.x a.x

def dy (q : Quantizers X Y W) (c : Flags) (a : Args X Y W) :=
  if c.high || c.dequant then a.g else q.g a.g

def slotPlan (k : Kernels X Y W) (q : Quantizers X Y W) (c : Flags) (a : Args X Y W) :
    Result X Y W where
  y := k.fwd (weight q c a) (q.x a.x) (if c.bias then some a.b else none)
  column := cols c
  cache := if c.cache then some (weight q c a) else if c.present then some a.cached else none
  dx := if c.dx then some (k.dx (backwardWeight q c a) (dy q c a)) else none
  dw := if c.dw then some (k.dw (backwardInput q c a) (dy q c a)) else none
  db := if c.bias then some (k.reduce a.g) else none
  save := c.dw && (c.high || (!c.dequant && c.save))

theorem columns (c : Replay) :
    replayColumns c = (c.cache && c.recompute && !c.phase && !c.high && !c.dequant) := by
  simp [replayColumns] <;> grind

theorem operands (k : Kernels X Y W) (q : Quantizers X Y W) (c : Flags) (a : Args X Y W) :
    python k q c a = slotPlan k q c a := by
  simp only [python, slotPlan, backwardInput, backwardWeight, weight, reuse, cols, dy,
    Result.mk.injEq]
  (repeat' apply And.intro) <;> grind

theorem refresh_then_reuse (k : Kernels X Y W) (q : Quantizers X Y W)
    (c : Flags) (a : Args X Y W) :
    let first := { c with cache := true, first := true }
    let next := { c with cache := true, first := false, present := true, columns := cols c }
    let saved := (python k q first a).cache
    saved = some (q.w a.w) ∧ reuse next ∧
    python k q next { a with cached := saved.getD a.w } = python k q first a := by
  simp only [operands, slotPlan, backwardWeight, backwardInput, dy, weight, reuse, cols]
  cases c.dx <;> cases c.high <;> cases c.dequant <;> simp

theorem replay_ready (c : Flags) :
    let r : Replay := ⟨true, true, false, false, c.high, c.dequant⟩
    reuse { c with cache := true, first := false, present := true, columns := replayColumns r } := by
  simp [columns, reuse, cols] <;> grind

variable [Zero Y] [Add Y] [Zero W] [Add W]

def math (r : Linear X Y W) (q : Quantizers X Y W) (c : Flags) (a : Args X Y W) :
    Result X Y W where
  y := (q.x a.x).map fun x =>
    if c.bias then r.mul (weight q c a) x + a.b else r.mul (weight q c a) x
  column := cols c
  cache := if c.cache then some (weight q c a) else if c.present then some a.cached else none
  dx := if c.dx then some ((dy q c a).map (r.adj (backwardWeight q c a))) else none
  dw := if c.dw then some ((dy q c a).zipWith r.outer (backwardInput q c a)).sum else none
  db := if c.bias then some a.g.sum else none
  save := c.dw && (c.high || (!c.dequant && c.save))

theorem values_correct {k : Kernels X Y W} {r : Linear X Y W} (hk : Contract k r)
    (q : Quantizers X Y W) (c : Flags) (a : Args X Y W)
    (aligned : (backwardInput q c a).length = (dy q c a).length) :
    python k q c a = math r q c a := by
  rw [operands]
  simp only [slotPlan, math, hk.fwd, hk.dx, hk.dw _ _ aligned, hk.reduce]
  cases c.bias <;> rfl

#print axioms values_correct
#print axioms replay_ready
#print axioms refresh_then_reuse
#print axioms columns
#print axioms operands
end GroupedQuantized
