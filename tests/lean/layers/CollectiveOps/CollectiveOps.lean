-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedCollectiveOps

namespace CollectiveOps

variable {R : Type} [Semiring R] {p n : ℕ} {net : Network R p n} (h : Contracts net)
include h

theorem gather (x : Local R p n) (r s : Fin p) (i : Fin n) :
    forwardAllGather net x r s i = x s i ∧ backwardReduceScatter net x r s i = x s i := by
  by_cases hp : p = 1
  · subst p
    simp [forwardAllGather, backwardReduceScatter, Subsingleton.elim r s]
  · simp [forwardAllGather, backwardReduceScatter, hp, h.gather]

theorem scatter (x : Full R p n) (s : Fin p) (i : Fin n) :
    forwardReduceScatter net x s i = ∑ r, x r s i ∧
    backwardAllGather net x s i = ∑ r, x r s i := by
  by_cases hp : p = 1
  · subst p
    simp [forwardReduceScatter, backwardAllGather, Subsingleton.elim s 0]
  · simp [forwardReduceScatter, backwardAllGather, hp, h.scatter]

theorem reduce (x : Local R p n) (r : Fin p) (i : Fin n) :
    forwardAllReduce net x r i = ∑ s, x s i ∧ backwardAllReduce net x r i = x r i := by
  by_cases hp : p = 1
  · subst p
    simp [forwardAllReduce, backwardAllReduce, Subsingleton.elim r 0]
  · simp [forwardAllReduce, backwardAllReduce, hp, h.reduce]

theorem gather_adjoint (x : Local R p n) (g : Full R p n) :
    fullPair g (forwardAllGather net x) = localPair (backwardAllGather net g) x := by
  have forward := fun r s i => (gather h x r s i).1
  have backward := fun s i => (scatter h g s i).2
  simp only [fullPair, localPair, forward, backward, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

theorem scatter_adjoint (x : Full R p n) (g : Local R p n) :
    localPair g (forwardReduceScatter net x) = fullPair (backwardReduceScatter net g) x := by
  have forward := fun s i => (scatter h x s i).1
  have backward := fun r s i => (gather h g r s i).2
  simp only [fullPair, localPair, forward, backward, Finset.mul_sum]
  symm
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

theorem reduce_shared_adjoint (x : Local R p n) (g : Fin n → R) (r : Fin p) :
    ∑ i, g i * forwardAllReduce net x r i =
      localPair (backwardAllReduce net (fun _ => g)) x := by
  have forward := fun i => (reduce h x r i).1
  have backward := fun s i => (reduce h (fun _ => g) s i).2
  simp only [localPair, forward, backward, Finset.mul_sum]
  rw [Finset.sum_comm]

#print axioms gather
#print axioms scatter
#print axioms reduce
#print axioms gather_adjoint
#print axioms scatter_adjoint
#print axioms reduce_shared_adjoint
end CollectiveOps
