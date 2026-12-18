-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace NormScatter

def projected (rows k p : Nat) (exposed sharded : Bool) : Option (List Nat) :=
  if exposed then some (if sharded then [rows * k / p] else [rows, k]) else none

theorem projected_iff (rows k p : Nat) (exposed sharded : Bool) :
    projected rows k p exposed sharded = projected rows k p exposed false ↔
      (exposed && sharded) = false := by
  cases exposed <;> cases sharded <;> simp [projected]

#print axioms projected_iff

end NormScatter
