-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsPostponed

namespace GroupedOps.Postponed

variable {X Y W S : Type} [Add Y] [AddCommGroup W]
  (k : Kernels X Y W S) (q : Quantized.Ops X Y W) (c : Config)
  (p : Params X Y W S)

def operands := {p with x := q.xColumn p.x, g := q.dyColumn p.g}

theorem saved (prior : Bool) (old : W) :
    let immediate := Experts.extracted k q c p
    extracted k q c p prior old =
      {Delayed.trace k c (operands q p) prior old with
        now := { immediate with dw := none, main := p.main }} := by
  rfl

theorem normalized (prior : Bool) (old : W) :
    Delayed.normalized c (extracted k q c p prior old) = Experts.extracted k q c p := by
  cases h : c.dw <;> cases f : c.fuse <;> cases prior <;>
    simp [Delayed.normalized, extracted, Experts.extracted, h, f]

variable {r : Linear X Y W S}

theorem products [Zero Y] (hk : Contract k r) (prior : Bool) (old : W) :
    Delayed.normalized c (extracted k q c p prior old) =
      Experts.stages (reference r {c with db := true}) q p := by
  rw [normalized,Experts.products hk]

abbrev Job (X Y W S : Type) := Quantized.Ops X Y W × Params X Y W S

def convertJob (j : Job X Y W S) := operands j.1 j.2

def step (reset : Bool) (w : W) (j : Job X Y W S) :=
  (extracted k j.1 {c with overwrite := reset} {j.2 with main := w} false w).mainAfter

theorem write (reset : Bool) (w : W) (j : Job X Y W S) (fused : c.fuse) :
    step k c reset w j =
      Delayed.write k {c with overwrite := reset} (convertJob j) false w := by
  simp [step,extracted,Delayed.write,Delayed.trace,convertJob,operands,fused]

theorem accumulation [Zero Y] (hk : Contract k r) (old : W) (j : Job X Y W S)
    (tail : List (Job X Y W S))
    (trained : c.dw) (fused : c.fuse) :
    tail.foldl (step k c false) (step k c true old j) =
    ((j :: tail).map fun t => ((convertJob t).g.zipWith r.outer (convertJob t).x).sum).sum := by
  have h := Delayed.microbatches k {c with overwrite := true} (convertJob j) hk false old
    (tail.map convertJob) trained (by simp)
  have f (reset : Bool) :
      step k c reset = fun w t => Delayed.write k {c with overwrite := reset} (convertJob t) false w :=
    funext fun w => funext fun t => write k c reset w t fused
  simp only [f]
  simpa [fused,Delayed.drain,List.foldl_map,Function.comp_def] using h

#print axioms saved
#print axioms normalized
#print axioms products
#print axioms write
#print axioms accumulation
end GroupedOps.Postponed
