-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPSharding

namespace NormMLP.Sharding

theorem failed_iff (c : Profile) :
    failed c ↔ c.sharded ∧ c.w32 ∧ ¬c.fp8 := by
  unfold failed
  grind

def schedule (c : Profile) : List Event :=
  if c.fp8 then
    [.cast .first, .cast .second] ++
    if c.sharded then
      [.cast .second, .dgrad .quantSecond, .clear .quantSecond,
       .cast .first, .dgrad .quantFirst, .clear .quantFirst]
    else [.dgrad .quantSecond, .dgrad .quantFirst]
  else if c.sharded && c.w32 then [.dgrad .missing]
  else [.dgrad .second, .dgrad .first]

theorem lifespan (c : Profile) : events c = schedule c := by
  cases s : c.sharded <;> cases w : c.w32 <;> cases f : c.fp8 <;>
    simp [events, schedule, s, w, f]

theorem backwards (c : Profile) :
    (impl c).2 = if failed c then none else (fake c).2 := by
  cases s : c.sharded <;> cases w : c.w32 <;> cases f : c.fp8 <;>
    simp [impl, fake, failed, s, w, f]

set_option maxHeartbeats 1000000 in
theorem agree_iff (c : Profile) :
    impl c = fake c ↔ ¬ (c.w32 ∧ (c.sharded ≠ c.fp8)) := by
  cases s : c.sharded <;> cases w : c.w32 <;> cases f : c.fp8 <;>
    simp [impl, fake, failed, s, w, f] <;> cases c.nonTN <;> cases c.gate <;> decide

#print axioms failed_iff
#print axioms lifespan
#print axioms backwards
#print axioms agree_iff
end NormMLP.Sharding
