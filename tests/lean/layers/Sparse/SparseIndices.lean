-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparseIndices

namespace Sparse.Indices

variable {q : Query}

theorem local_exact (j : Int) (hj : 0 ≤ j) :
    (∃ i, 0 ≤ i ∧ i < q.window ∧ pyLocal q i = j) ↔
      q.start ≤ j ∧ q.token - q.window < j ∧ j ≤ q.token := by
  unfold pyLocal
  constructor
  · rintro ⟨i, _, _, h⟩
    split at h <;> omega
  · intro h
    refine ⟨j - q.token + q.window - 1, by omega, by omega, ?_⟩
    split <;> omega

theorem local_safe (h : Valid q) (i : Int) (hw : i < q.window) :
    pyLocal q i = -1 ∨ q.start ≤ pyLocal q i ∧ pyLocal q i < q.total := by
  unfold Valid at h
  unfold pyLocal
  split <;> omega

theorem csa (q : Query) (j : Int) :
    pyCSA q j = if Visible q j then q.total + j else -1 := by
  simp [pyCSA, Visible, and_assoc, Int.add_comm j q.total]

theorem hca (i : Int) (hi : 0 ≤ i) :
    pyHCA q i = if Visible q (q.offset + i) then q.total + (q.offset + i) else -1 := by
  have above : q.offset ≤ q.offset + i := by omega
  have shift : q.offset + i - q.offset = i := by omega
  simp [pyHCA, Visible, above, shift, Int.add_comm (q.offset + i) q.total]

theorem hca_exact (h : Valid q) (j cap : Int) (hj : 0 ≤ j) (hc : q.limit - q.offset ≤ cap) :
    (∃ i, 0 ≤ i ∧ i < cap ∧ pyHCA q i = q.total + j) ↔ Visible q j := by
  constructor
  · rintro ⟨i,hi,_,out⟩
    rw [hca i hi] at out
    split at out
    · rename_i active
      rwa [Int.add_left_cancel out] at active
    · unfold Valid at h
      omega
  · intro active
    have bounds := active
    unfold Visible at bounds
    have hi : 0 ≤ j - q.offset := by omega
    refine ⟨j - q.offset, hi, by omega, ?_⟩
    rw [hca _ hi, show q.offset + (j - q.offset) = j by omega]
    simp [active]

theorem csa_exact (h : Valid q) (j : Int) (hj : 0 ≤ j) :
    pyCSA q j = q.total + j ↔ Visible q j := by
  rw [csa]
  unfold Valid at h
  split <;> simp_all <;> omega

theorem complete_blocks (h : Valid q) (j : Int) :
    Visible q j ↔ q.offset ≤ j ∧ j < q.limit ∧
      j < q.offset + (q.token - q.start + 1) / q.ratio := by
  have hr : 0 < q.ratio := h.2.2.2.2.2.1
  unfold Visible
  rw [← Int.le_ediv_iff_mul_le hr]
  omega

#print axioms local_exact
#print axioms local_safe
#print axioms csa
#print axioms hca
#print axioms hca_exact
#print axioms csa_exact
#print axioms complete_blocks

end Sparse.Indices
