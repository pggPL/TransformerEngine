-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparseConstruction

namespace Sparse.Construction
open Sparse.Admission

theorem compressor (h w r weights : Nat) (overlap : Bool) :
    pyComp h w r weights overlap = compression h w r weights overlap := by
  cases overlap <;> simp [pyComp,compression,Nat.mul_two,Nat.two_mul]

theorem indexer (h q w n topK r : Nat) :
    pyIndex h q w n topK r = selection h q w n topK r := by
  simp [pyIndex, selection, compression, Nat.mul_two, Nat.two_mul, Nat.mul_comm n w]

theorem geometry (c : Request) (valid : Constructor c)
    (custom : Bool) (initial : Option Nat) :
    pyPlan c custom initial = attention c custom initial := by
  have head : c.head = 512 := valid.2.2.1
  cases initial <;> cases custom <;> cases b : (c.kind == "compressed_sparse_attention") <;>
    simp [pyPlan, attention, head, compression, selection, b, Nat.mul_comm c.indexHeads 128]

theorem groups_exact (c : Request) (valid : Constructor c)
    (custom : Bool) (initial : Option Nat) :
    let a := pyPlan c custom initial
    a.grouped.1 * a.groups = a.up.2 ∧ a.grouped.2 = a.output.1 ∧ a.output.2 = c.hidden := by
  have divisible : (64 * c.head) % c.groups = 0 := by unfold Constructor at valid; grind
  rw [geometry _ valid]
  exact ⟨Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero divisible), rfl, rfl⟩

#print axioms compressor
#print axioms indexer
#print axioms geometry
#print axioms groups_exact

end Sparse.Construction
