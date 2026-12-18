-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparse

namespace Sparse

variable {T : Type} {o : Ops T} {p : Projection T}
variable (h : ProjectionContract o p) (c : Config)

include h in
theorem compressor_correct (packed weighted overlap : Bool) (width : Nat) (x cu cc : T)
    (total : Nat) :
    pyCompression o c packed weighted overlap width x cu cc total =
      compression o p c packed weighted overlap width x cu cc total := by
  cases packed <;> cases weighted <;>
    simp only [pyCompression, compression, h.first, h.second, h.third] <;> rfl

include h in
theorem indexer_correct (packed ctx : Bool) (x residual cu cc : T) (total : Nat) :
    pyIndex o c packed ctx x residual cu cc total =
      let s := selection o p c packed x residual cu cc total
      (s.1, if ctx then some s.2 else none) := by
  cases packed <;> cases ctx <;>
    simp only [pyIndex, selection, h.first, h.second, h.third] <;> rfl

include h in
theorem dsv4_correct (layout : Layout) (mode : Mode) (x cu : T) :
    pyAttention o c layout mode x cu = attention o p c layout mode x cu := by
  cases layout <;> cases mode <;>
    simp only [pyAttention, attention, h.first, h.second, h.third] <;> rfl

include h in
theorem context_preserves_output (layout : Layout) (x cu : T) :
    (pyAttention o c layout .aux x cu).1 = (pyAttention o c layout .csa x cu).1 := by
  rw [dsv4_correct h, dsv4_correct h]
  rfl

theorem packed_capacity (lengths : List Nat) (r : Nat) (hr : 0 < r) :
    (pyBudget lengths r).1 ≤ (pyBudget lengths r).2 := by
  simp only [pyBudget]
  rw [Nat.le_div_iff_mul_le hr]
  induction lengths with
  | nil => simp
  | cons n rest ih =>
    simp only [List.map_cons, List.sum_cons, Nat.add_mul]
    exact Nat.add_le_add (Nat.div_mul_le_self n r) ih

theorem packed_padding (last : T → Nat) (zeroRow : T → Nat → Prop)
    (mask : ∀ t n b i, last b ≤ i → i < n → zeroRow (o.zeroTail t n b) i)
    (rms : ∀ tag t i, zeroRow t i → zeroRow (o.norm tag t) i)
    (weighted overlap : Bool) (width : Nat) (x cu cc : T) (total i : Nat)
    (lo : last cc ≤ i) (hi : i < total) :
    zeroRow (pyCompression o c true weighted overlap width x cu cc total).1 i := by
  cases weighted <;> apply rms <;> exact mask _ _ _ _ lo hi

#print axioms context_preserves_output
#print axioms packed_capacity
#print axioms packed_padding
#print axioms compressor_correct
#print axioms indexer_correct
#print axioms dsv4_correct

end Sparse
