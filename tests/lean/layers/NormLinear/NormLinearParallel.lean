-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearCorrectness

namespace NormLinearChecked.Parallel
open NormMeta TELinear Joint

theorem row_blocked : rowRejected = true := by rfl

def slots (c : Config) (d : Dims) (p : Nat) (seq : Bool) : List Slot :=
  let rows := if seq then d.m*p else d.m
  let full := c.gathered && seq
  let z := if c.returnNorm && !full then ref "ln_out"
           else if c.dw || c.returnNorm then bf [d.m,d.k] else none
  let stat := plain (dense [d.m]) "fp32" "gpu"
  [bf [rows,d.n], if c.returnNorm then bf [if full then rows else d.m, d.k] else none,
   ref "inp", ref "weight", ref "weight", none, ref "ln_weight", z,
   if c.rms then none else stat, stat, if c.dx then bf [d.m,d.k] else none, bf [d.k],
   if c.rms then none else bf [d.k], if c.dw then bf [d.n,d.k] else none, none]

theorem metadata (c : Config) (d : Dims) (p : Nat) :
    singleimpl c d 1 = slots c d 1 false ∧ agree (singleimpl c d 1) (singlefake c d 1) ∧
    tpimpl c d p = slots c d p false ∧ agree (tpimpl c d p) (tpfake c d p) ∧
    spimpl c d p = slots c d p true ∧ agree (spimpl c d p) (spfake c d p) := by
  simp [agree, slots, singleimpl, singlefake, tpimpl, tpfake, spimpl, spfake, bf]
  grind

def schedule (tp seq dw : Bool) : List String :=
  let collective := if seq then "scatter" else "reduceAll"
  ["norm"] ++ (if seq then ["gather"] else []) ++ ["project"] ++
  (if seq && dw then ["gather"] else []) ++ ["inputGrad"] ++
  (if tp then [collective] else []) ++ (if seq && dw then ["wait_gather"] else []) ++
  (if dw then ["weightGrad"] else []) ++ (if tp then ["wait_" ++ collective] else []) ++
  ["pull"]

theorem synchronization (c : Config) :
    singleEvents c = schedule false false c.dw ∧
    tpEvents c = schedule true false c.dw ∧ spEvents c = schedule true true c.dw := by
  cases h : c.dw <;> simp [singleEvents, tpEvents, spEvents, schedule, h]

variable {m n k p : Nat} {t : Tex n k}

def localResidual (c : Config) (h : Rank p m k) :=
  if c.returnNorm then h else 0

def localRef (c : Config) (a : Inputs p m n k m) (dz : Rank p m k) : Result p m n k m :=
  let grad := dz + localResidual c a.h
  ⟨fun i => forward (a.z i) (a.w i) 0, chose c.returnNorm a.z, none, grad, a.pull grad,
   fun i => dW (a.g i) (a.z i)⟩

def contribution (a : Inputs p m n k m) : Rank p m k :=
  fun i => dX (a.g i) (a.w i)

def tpRef (c : Config) (a : Inputs p m n k m) :=
  localRef c a (fun _ => ∑ i, dX (a.g i) (a.w i))

def spRef (c : Config) (a : Inputs p m n k (m*p)) : Result p m n k (m*p) :=
  let z := fun j => a.z (a.order.symm j).1 (a.order.symm j).2
  let part := fun i j => ∑ r, dX (a.g r) (a.w r) (a.order (i,j))
  let extra := if c.gathered then scatter a.order a.total else a.h
  let grad := part + localResidual c extra
  ⟨fun i => forward z (a.w i) 0, chose (c.returnNorm && !c.gathered) a.z,
   chose (c.returnNorm && c.gathered) (gather a.order a.z), grad, a.pull grad,
   fun i => dW (a.g i) z⟩

theorem single_values_iff (ht : TexContracts t) (c : Config) (a : Inputs 1 m n k m) :
    single t c a = localRef c a (contribution a) ↔
      ((c.returnNorm && c.gathered) = true → a.h = 0) := by
  unfold single localRef contribution localResidual project weightGrad inputGrad
  cases r : c.returnNorm <;> cases g : c.gathered <;>
    simp [chose, ht.tn, ht.nn, ht.nt]
  grind

theorem tp_values_iff (ht : TexContracts t) (c : Config) (a : Inputs p m n k m) :
    tp t c a = tpRef c a ↔
      ((c.returnNorm && c.gathered) = true → a.h = 0) := by
  unfold tp tpRef localRef localResidual project weightGrad inputGrad reduceAll
  cases r : c.returnNorm <;> cases g : c.gathered <;>
    simp [chose, ht.tn, ht.nn, ht.nt]
  grind

theorem sp_values_iff (ht : TexContracts t) (c : Config) (a : Inputs p m n k (m*p)) :
    sp t c a = spRef c a ↔
      ((c.returnNorm && c.gathered) = true → scatter a.order a.total = 0) := by
  unfold sp spRef localResidual project weightGrad inputGrad scatter gather
  cases r : c.returnNorm <;> cases g : c.gathered <;>
    simp [chose, ht.tn, ht.nn, ht.nt]
  grind

theorem gather_adjoint (e : Order p m) (g : Rank p (m*p) k) (v : Rank p m k) :
    (∑ i, pair (g i) (gather e v i)) = ∑ i, pair (scatter e g i) (v i) := by
  have split (r : Fin p) :
      pair (g r) (gather e v r) = ∑ i, ∑ j, ∑ l, g r (e (i,j)) l * v i j l := by
    unfold pair gather
    rw [← Equiv.sum_comp e]
    simp [Fintype.sum_prod_type]
  simp only [split]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  unfold pair scatter
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]
  simp [Finset.sum_apply, Finset.sum_mul]

theorem single_beta (ht : TexContracts t) (a : Inputs 1 16 n k 16)
    (g : a.g = 0) (h : a.h = fun _ _ _ => 1) :
    let c : Config := ⟨false, true, true, true, true⟩
    db ((single t c a).dz 0) = 0 ∧
      db ((localRef c a (contribution a)).dz 0) = fun _ => 16 := by
  dsimp only
  unfold single localRef localResidual contribution inputGrad
  constructor <;> funext j <;> simp [ht.nn, db, dX, mm, h, g]

#print axioms gather_adjoint
#print axioms single_beta
#print axioms row_blocked
#print axioms metadata
#print axioms synchronization
#print axioms single_values_iff
#print axioms tp_values_iff
#print axioms sp_values_iff

end NormLinearChecked.Parallel
