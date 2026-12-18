-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedCollectiveOpsCorrectness
import Fuser

namespace CollectiveOps
open LinearMeta

def action : Kind → Bool → Comm
  | .AllGather, false | .ReduceScatter, true => .gather
  | .AllGather, true | .ReduceScatter, false => .scatter
  | .AllReduce, false => .reduce
  | .AllReduce, true => .none

def width (op : Kind) (back : Bool) (rows ranks : Nat) : Nat :=
  match action op back with
  | .gather => rows * ranks
  | .scatter => rows / ranks
  | _ => rows

def expected (op : Kind) (back : Bool) (x : Operand) (ranks : Nat) : Observation :=
  let comm := if ranks == 1 then Comm.none else action op back
  let shape := width op back x.rows ranks :: x.tail
  let layout := match comm with
    | .none => if x.contiguous then dense shape else ⟨shape, x.strides⟩
    | _ => dense shape
  let shares := match comm with
    | .none => true
    | .reduce => x.contiguous
    | _ => false
  ⟨.plain layout x.dtype x.device, shares, comm⟩

theorem metadata (op : Kind) (back : Bool) (x : Operand) (ranks : Nat) :
    eager op back x ranks = expected op back x ranks := by
  by_cases h : ranks = 1
  · subst ranks
    cases op <;> cases back <;> cases d : x.contiguous <;> simp [eager, expected, width, action, d]
  · have hh : (ranks == 1) = false := by simp [h]
    cases op <;> cases back <;> cases d : x.contiguous <;> simp only [eager, expected, width,
      action, hh, d] <;> rfl

theorem fake_matches_real (op : Kind) (back : Bool) (x : Operand) (ranks : Nat)
    (badKw extras opaqueOK childOK : Bool) (custom : Observation) :
    TEFuser.run (TEFuser.useCustom true (registered op back) badKw extras opaqueOK childOK)
      (compiled op back x ranks) custom = eager op back x ranks := by
  have h : registered op back = false := by cases op <;> cases back <;> rfl
  rw [h, TEFuser.unregistered]
  rfl

theorem gradient_rows (op : Kind) (rows ranks : Nat) (positive : ranks > 0)
    (aligned : op = .ReduceScatter → ranks ∣ rows) :
    width op true (width op false rows ranks) ranks = rows := by
  cases op with
  | AllGather => exact Nat.mul_div_cancel rows positive
  | ReduceScatter => exact Nat.div_mul_cancel (aligned rfl)
  | AllReduce => rfl

#print axioms metadata
#print axioms fake_matches_real
#print axioms gradient_rows
#print axioms gather_adjoint
#print axioms scatter_adjoint
#print axioms reduce_shared_adjoint
end CollectiveOps
