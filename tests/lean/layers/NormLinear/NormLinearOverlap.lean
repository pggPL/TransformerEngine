-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearOverlap

namespace NormLinearOverlap
open NormLinearChecked NormLinearChecked.Parallel NormMeta TELinear Joint

def expected (c : Request) (d : Dims) (p : Nat) : List Slot :=
  let wt := if c.fp8 then fp "bf16" "weight" d.n d.k true false else ref "weight"
  let z := if c.fp8 && (c.returnNorm || c.dw) then fp "bf16" "input" d.m d.k true false
           else if c.returnNorm then ref "ln_out" else if c.dw then bf [d.m,d.k] else none
  let stat := plain (dense [d.m]) "fp32" "gpu"
  [bf [d.m*p,d.n], if c.returnNorm then bf [d.m,d.k] else none,
   ref "inp", wt, ref "weight", none, ref "ln_weight", z,
   if c.rms then none else stat, stat, bf [d.m,d.k], bf [d.k],
   if c.rms then none else bf [d.k], if c.dw then bf [d.n,d.k] else none, none]

theorem metadata (c : Request) (d : Dims) (p : Nat) :
    impl c d p = expected c d p ∧ agree (impl c d p) (fake c d p) := by
  simp [agree, expected, impl, fake, bf, fp]
  grind

theorem reduction (c : Request) :
    launches c = (if c.rsD || (c.mp && c.bulkD) then [.dgrad]
                  else if !c.mp && c.bulkW then (if c.dw then [.wgrad] else [])
                  else [.nccl]) := by
  unfold launches
  grind

theorem no_reduction_iff (c : Request) : launches c = [] ↔ missing c = true := by
  rw [reduction]
  unfold missing
  grind

theorem gathering (c : Request) :
    gathers c = [if c.ag && !c.returnNorm then .fused else .nccl] ++
      (if c.bulkD && !c.mp && !c.rsD then [.bulk] else if c.dw then [.nccl] else []) := by
  unfold gathers
  grind

variable {p m n k : Nat} {t : Tex n k}

set_option maxHeartbeats 1500000 in
theorem values_iff (ht : TexContracts t) (q : Quant p m n k) (c : Request)
    (a : Inputs p m n k (m*p)) :
    execute (products t) (network a.order) q c a = reference q c a ↔
      (missing c = true →
        (network a.order).chunk (pieces q c a) = scatter a.order (pieces q c a)) := by
  dsimp only [execute, reference, products, network, pieces]
  unfold project inputGrad weightGrad gather scatter
  cases f : c.fp8 <;> cases r : c.returnNorm <;> cases w : c.dw <;>
    simp [missing, w, ht.tn, ht.nn, ht.nt, chose] <;> grind

def frozen : Request := ⟨false, false, false, false, false, false, false, true, false⟩

theorem two_ranks {t : Tex 1 1} (ht : TexContracts t) (q : Quant 2 1 1 1)
    (a : Inputs 2 1 1 1 (1*2)) (hw : a.w = fun _ _ _ => 1) (hg : a.g = fun _ _ _ => 1) :
    (execute (products t) (network a.order) q frozen a).dz = (fun _ _ _ => 1) ∧
    (reference q frozen a).dz = (fun _ _ _ => 2) := by
  constructor <;> funext i j l <;>
    simp [execute, reference, products, network, inputGrad, frozen, ht.nn, dX, mm,
      hw, hg]

#print axioms metadata
#print axioms reduction
#print axioms gathering
#print axioms no_reduction_iff
#print axioms values_iff
#print axioms two_ranks

theorem linear_metadata (c : Request) (d : Dims) (p : Nat) :
    let wt := if c.fp8 then fp "bf16" "weight" d.n d.k true false else ref "weight"
    let x := if c.fp8 then fp "bf16" "input" d.m d.k true false else ref "inp"
    linearImplSlots c d p = [bf [d.m*p,d.n], if c.dw then x else none,
      wt, ref "weight", none, if c.dw then bf [d.n,d.k] else none, bf [d.m,d.k], none] ∧
    agree (linearImplSlots c d p) (linearFakeSlots c d p) := by
  cases h : c.fp8 <;> simp [linearImplSlots, linearFakeSlots, agree, bf, fp, h]

theorem linear_routes (c : Request) :
    linearImplReductions c = launches c ∧ linearEagerReductions c = launches c := by
  simp [linearImplReductions, linearEagerReductions, launches]

theorem linear_eager (q : Quant p m n k) (c : Request)
    (a : Inputs p m n k (m*p)) :
    linearEager (products t) (network a.order) q c a =
      linearImpl (products t) (network a.order) q c a := by
  rfl

def linearReference (q : Quant p m n k) (c : Request) (a : Inputs p m n k (m*p)) :
    Projection p m n k :=
  let v := reference q { c with returnNorm := false } a
  ⟨v.y, v.dz, v.dw⟩

set_option maxHeartbeats 1500000 in
theorem linear_values_iff (ht : TexContracts t) (q : Quant p m n k) (c : Request)
    (a : Inputs p m n k (m*p)) :
    linearImpl (products t) (network a.order) q c a = linearReference q c a ↔
      (missing c = true →
        (network a.order).chunk (pieces q c a) = scatter a.order (pieces q c a)) := by
  dsimp only [linearImpl, linearReference, reference, products, network, pieces]
  unfold project inputGrad weightGrad gather scatter
  cases f : c.fp8 <;> cases w : c.dw <;>
    simp [missing, w, ht.tn, ht.nn, ht.nt, chose] <;> grind

theorem linear_counterexample {t : Tex 1 1} (ht : TexContracts t) (q : Quant 2 1 1 1)
    (a : Inputs 2 1 1 1 (1*2)) (hw : a.w = fun _ _ _ => 1) (hg : a.g = fun _ _ _ => 1) :
    (linearImpl (products t) (network a.order) q frozen a).dx = (fun _ _ _ => 1) ∧
    (linearReference q frozen a).dx = (fun _ _ _ => 2) := by
  constructor <;> funext i j l <;>
    simp [linearImpl, linearReference, reference, products, network, inputGrad, frozen, ht.nn,
      dX, mm, hw, hg]

#print axioms linear_metadata
#print axioms linear_routes
#print axioms linear_eager
#print axioms linear_values_iff
#print axioms linear_counterexample

end NormLinearOverlap
