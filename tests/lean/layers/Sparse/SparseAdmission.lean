-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparseAdmission

namespace Sparse.Admission

def PythonAccepts (c : Request) : Prop :=
  (¬ ctorRejects c ∧ ¬ ropeRejects c) ∧ ¬ forwardRejects c ∧ (c.packed → ¬ packedRejects c)

theorem constructor_iff (c : Request) :
    Constructor c ↔ ¬ ctorRejects c ∧ ¬ ropeRejects c := by
  simp [Constructor, ctorRejects, ropeRejects, Request.packed, Request.csa, not_or]
  grind

private theorem complete (m r : Nat) (hr : 0 < r) : m / r ≠ 0 ↔ r ≤ m := by
  rw [← Nat.pos_iff_ne_zero]
  change 1 ≤ m / r ↔ _
  rw [Nat.le_div_iff_mul_le hr, Nat.one_mul]

theorem packed_iff (c : Request) (hr : 0 < c.ratio) : Packed c ↔ ¬ packedRejects c := by
  simp [Packed, packedRejects, not_or, complete _ _ hr]
  grind

theorem valid_iff_python (c : Request) : ValidConfig c ↔ PythonAccepts c := by
  unfold ValidConfig PythonAccepts
  rw [← constructor_iff]
  by_cases hc : Constructor c
  · have hr : 0 < c.ratio := by unfold Constructor at hc; grind
    by_cases hp : c.packed <;>
      simp [hc, hp, forwardRejects, not_or, packed_iff c hr, complete _ _ hr] <;> grind
  · simp [hc]

def Headers (c : Request) : Prop :=
  c.hasCu ∧ c.cuTensor ∧ c.cuInt32 ∧ c.cuRank = 1 ∧ 0 < c.batch ∧
  c.cuDense ∧ c.cuDevice ∧ c.hasMax ∧ c.maxInt

def Exact (c : Request) (xs : List Nat) : Prop :=
  c.batch = xs.length ∧ c.tokens = xs.sum ∧ c.seq ∈ xs ∧
  ∀ n ∈ xs, 0 < n ∧ n ≤ c.seq

def EveryWindow (c : Request) (xs : List Nat) : Prop := ∀ n ∈ xs, c.ratio ≤ n

private theorem sum_bound {k : Nat} {xs : List Nat} (h : k ∈ xs) : k ≤ xs.sum := by
  induction xs with
  | nil => contradiction
  | cons x xs ih =>
    simp only [List.mem_cons] at h
    rw [List.sum_cons]
    rcases h with rfl | h
    · omega
    · have := ih h
      omega

theorem packed_gap (c : Request) (xs : List Nat) (hr : 0 < c.ratio)
    (headers : Headers c) (faithful : Exact c xs) :
    (¬ packedRejects c ∧ ¬ EveryWindow c xs) ↔
      (∃ i ∈ xs, i < c.ratio) ∧ (∃ j ∈ xs, c.ratio ≤ j) := by
  obtain ⟨_,sum,mem,bounded⟩ := faithful
  rw [← packed_iff c hr]
  constructor
  · intro h
    have large : c.ratio ≤ c.seq := by unfold Packed at h; grind
    refine ⟨?_, c.seq,mem,large⟩
    exact Classical.byContradiction fun no =>
      h.2 fun i hi => Nat.le_of_not_gt fun lt => no ⟨i,hi,lt⟩
  · rintro ⟨⟨i,hi,lt⟩,⟨j,hj,le⟩⟩
    have maxBound := (bounded j hj).2
    have sumBound := sum_bound hj
    refine ⟨?_, fun all => Nat.not_le.mpr lt (all i hi)⟩
    unfold Headers at headers
    unfold Packed
    grind

private theorem two_members {i j : Nat} {xs : List Nat} (hi : i ∈ xs) (hj : j ∈ xs)
    (lt : i < j) : i + j ≤ xs.sum ∧ 2 ≤ xs.length := by
  induction xs with
  | nil => contradiction
  | cons x xs ih =>
    simp only [List.mem_cons] at hi hj
    rw [List.sum_cons, List.length_cons]
    rcases hi with rfl | hi <;> rcases hj with rfl | hj
    · omega
    · have := sum_bound hj
      have := List.length_pos_of_mem hj
      omega
    · have := sum_bound hi
      have := List.length_pos_of_mem hi
      omega
    · have := ih hi hj
      omega

theorem minimal (c : Request) (xs : List Nat) (hr : 0 < c.ratio)
    (headers : Headers c) (faithful : Exact c xs)
    (gap : ¬ packedRejects c ∧ ¬ EveryWindow c xs) :
    2 ≤ c.ratio ∧ 2 ≤ c.batch ∧ 3 ≤ c.tokens := by
  obtain ⟨⟨i,hi,lo⟩,⟨j,hj,le⟩⟩ := (packed_gap c xs hr headers faithful).mp gap
  have bounds := two_members hi hj (Nat.lt_of_lt_of_le lo le)
  obtain ⟨batch,tokens,_,positive⟩ := faithful
  have := (positive i hi).1
  omega

def witness : Request :=
  ⟨"heavily_compressed_attention","thd",512,64,512,128,64,2,8,128,64,512,
    false,false,2,512,2,2,3,true,true,true,true,1,true,true,true⟩

theorem short_sequence :
    PythonAccepts witness ∧ Exact witness [1,2] ∧ ¬ EveryWindow witness [1,2] := by
  rw [← valid_iff_python]
  simp [ValidConfig, Constructor, Request.packed, Request.csa, Packed, witness, Exact, EveryWindow]

#print axioms packed_gap
#print axioms minimal
#print axioms short_sequence

#print axioms constructor_iff
#print axioms packed_iff
#print axioms valid_iff_python

end Sparse.Admission
