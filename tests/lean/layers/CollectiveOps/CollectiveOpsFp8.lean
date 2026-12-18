-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedCollectiveOpsFp8

namespace CollectiveOps.FP8

def expected (op : Kind) (back : Bool) (rows ranks : Nat) : Meta :=
  let comm := if ranks = 1 then Comm.none else action op back
  let shares := match comm with | .none => true | _ => false
  let encoded := match comm with | .gather | .none => true | _ => false
  ⟨width op back rows ranks, comm, shares, encoded⟩

theorem metadata (op : Kind) (back : Bool) (rows ranks : Nat) :
    eager.observe op back rows ranks = expected op back rows ranks ∧
    compiled.observe op back rows ranks = eager.observe op back rows ranks := by
  refine ⟨?_, rfl⟩
  by_cases h : ranks = 1
  · subst ranks
    cases op <;> cases back <;> simp [eager.observe, expected, width, action]
  · have hh : (ranks == 1) = false := by simp [h]
    cases op <;> cases back <;> simp only [eager.observe, expected, width, action, h, hh,
      ite_false]

variable {R : Type} [Semiring R] {p n : Nat} {net : Network R p n}

theorem scale_iff (h : Contracts net) (i : Fin n) (scale : Fin p → R) :
    (∀ x, eager.forwardAllGather net scale x = forwardAllGather net (decode scale x)) ↔
      ∀ r s, scale r = scale s := by
  by_cases hp : p = 1
  · subst p
    simp [eager.forwardAllGather, forwardAllGather]
  constructor
  · intro same r s
    have e := congrFun (congrFun (congrFun (same (fun _ _ => 1)) r) s) i
    simpa [eager.forwardAllGather, forwardAllGather, hp, decodeFull, decode, h.gather] using e
  · intro shared x
    funext r s j
    simp [eager.forwardAllGather, forwardAllGather, hp, decodeFull, decode, h.gather, shared r s]

theorem routes (net : Network R p n) (scale : Fin p → R) (x : Local R p n) (g : Full R p n) :
    eager.backwardReduceScatter net scale x = eager.forwardAllGather net scale x ∧
    eager.forwardReduceScatter net scale g = forwardReduceScatter net (decodeFull scale g) ∧
    eager.backwardAllGather net scale g = backwardAllGather net (decodeFull scale g) ∧
    eager.forwardAllReduce net scale x = forwardAllReduce net (decode scale x) ∧
    eager.backwardAllReduce net scale x = backwardAllReduce net (decode scale x) := by
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem gather_adjoint (h : Contracts net) (i : Fin n) (scale sg : Fin p → R)
    (shared : ∀ r s, scale r = scale s) (x : Local R p n) (g : Full R p n) :
    fullPair (decodeFull sg g) (eager.forwardAllGather net scale x) =
      localPair (eager.backwardAllGather net sg g) (decode scale x) := by
  rw [(scale_iff h i scale).mpr shared, (routes net sg x g).2.2.1]
  exact CollectiveOps.gather_adjoint h _ _

theorem scatter_adjoint (h : Contracts net) (i : Fin n) (scale sg : Fin p → R)
    (shared : ∀ r s, sg r = sg s) (x : Full R p n) (g : Local R p n) :
    localPair (decode sg g) (eager.forwardReduceScatter net scale x) =
      fullPair (eager.backwardReduceScatter net sg g) (decodeFull scale x) := by
  rw [(routes net scale g x).2.1, (routes net sg g x).1, (scale_iff h i sg).mpr shared]
  exact CollectiveOps.scatter_adjoint h _ _

theorem compiled_routes (net : Network R p n) (scale : Fin p → R)
    (x : Local R p n) (g : Full R p n) :
    compiled.backwardReduceScatter net scale x = eager.backwardReduceScatter net scale x ∧
    compiled.forwardAllGather net scale x = eager.forwardAllGather net scale x ∧
    compiled.forwardReduceScatter net scale g = eager.forwardReduceScatter net scale g ∧
    compiled.backwardAllGather net scale g = eager.backwardAllGather net scale g ∧
    compiled.forwardAllReduce net scale x = eager.forwardAllReduce net scale x ∧
    compiled.backwardAllReduce net scale x = eager.backwardAllReduce net scale x := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

#print axioms metadata
#print axioms scale_iff
#print axioms routes
#print axioms gather_adjoint
#print axioms scatter_adjoint
#print axioms compiled_routes
end CollectiveOps.FP8
