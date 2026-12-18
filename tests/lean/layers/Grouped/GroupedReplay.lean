-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedReplay

namespace GroupedReplay
open GroupedQuantized
variable {X Y W : Type}

def flag (c : Control) := c.capturing && c.supplied

def config (c : Control) : Flags :=
  { cache := c.cache || flag c
    first := if flag c then !c.skip else c.first
    present := c.cache
    columns := c.cache && c.enabled && !c.high && !c.dequant
    dx := c.dx
    dw := true
    bias := false
    save := false
    high := c.high
    dequant := c.dequant }

def expected (k : TEGrouped.Kernels X Y W) (q : Quantizers X Y W) (c : Control)
    (a : Args X Y W) : Pair X Y W :=
  let step := slotPlan k q (config c) a
  { first := k.fwd (q.w a.w) (q.x a.x) none
    columns := (config c).columns
    afterFirst := if c.cache then some (q.w a.w) else none
    overwrite := c.cache && c.first && !flag c
    y := step.y
    dx := step.dx
    cache := step.cache
    dw := step.dw }

theorem two_calls (k : TEGrouped.Kernels X Y W) (q : Quantizers X Y W) (c : Control)
    (a : Args X Y W) :
    python k q c a = expected k q c a := by
  simp only [python, expected, config, flag, slotPlan, weight, reuse, cols, dy, backwardInput,
    backwardWeight, Pair.mk.injEq]
  (repeat' apply And.intro) <;> grind

theorem replay_equivalent (k : TEGrouped.Kernels X Y W) (q : Quantizers X Y W) (c : Control)
    (a : Args X Y W) :
    let replay := python k q c { a with cached := q.w a.w }
    let fresh := GroupedQuantized.python k q { config c with present := false } a
    replay.first = replay.y ∧ replay.y = fresh.y ∧ replay.dx = fresh.dx ∧
    replay.dw = fresh.dw ∧ replay.cache = fresh.cache := by
  simp [two_calls, operands, expected, slotPlan, config, weight, reuse, backwardWeight,
    backwardInput, dy] <;> grind

#print axioms two_calls
#print axioms replay_equivalent
end GroupedReplay
