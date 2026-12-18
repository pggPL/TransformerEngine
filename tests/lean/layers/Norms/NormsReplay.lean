-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormsReplay

namespace FuserReplay

def boundary : List Sources → Nat
  | [] => 0
  | h :: t => if needed h then 0 else boundary t + 1

theorem frozen_prefix (xs : List Sources) :
    boundary xs = (xs.takeWhile fun x => !x.parameter && !x.extra).length := by
  induction xs with
  | nil => rfl
  | cons h t ih =>
    rcases h with ⟨_ | _, _ | _⟩ <;> simp [boundary, needed, ih]

def start (c : Config) : Nat :=
  if !c.enabled then 2 else if c.inp then 0 else boundary [⟨c.first,false⟩,⟨c.second,false⟩]

def expected (c : Config) : Report :=
  let first := c.enabled && (c.inp || c.first)
  let second := first || (c.enabled && c.second)
  let share := !second && !c.power && !c.override
  ⟨start c, 2 * (first.toNat + second.toNat), first, first, second, share,
    if share then 1 else 2, if c.override then 4 else 1⟩

theorem replay_correct (c : Config) : replay c = expected c := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

theorem refresh_cutoff (c : Config) :
    (replay c).shared = true ↔
      (replay c).cut = 2 ∧ c.power = false ∧ c.override = false := by
  rw [replay_correct]
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> decide

#print axioms frozen_prefix
#print axioms replay_correct
#print axioms refresh_cutoff
end FuserReplay
