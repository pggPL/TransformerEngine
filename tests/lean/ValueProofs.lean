-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedValues
import Gradient

namespace LinearValues
open TELinear Joint LinearState

variable {m n k : ℕ} {t : Tex n k}

theorem values_correct (ht : TexContracts t) (c : Flags) (a : Inputs m n k)
    (old : Mat n k) (q : Quantizers m n k) :
    extracted c a old t q = reference c a old q := by
  apply Result.ext <;>
    simp only [extracted, reference, chose, workspace, delta, Flags.quantBwd, Flags.reset, ht.tn,
      ht.nn, ht.nt, ht.adds, ht.reduce, exactOps, Option.getD_some, Option.getD_none] <;>
    grind

def batch (c : Flags) (a : Inputs m n k) : Batch m n k :=
  let w := { (default : W) with
    dw := c.dw, delay := c.delay, fuse := c.fuse, overwrite := c.overwrite
    known := c.known, first := c.first, gpuFlag := false }
  let cfg := { (default : Config) with
    w := w, dx := c.dx, bias := c.bias, trainB := c.trainB
    returnX := c.extra, returnB := false, same := true, fp8 := false, debug := false }
  ⟨cfg, a.x, a.w, a.b, a.g, a.r, 0⟩

def project (p : Output m n k × Snapshot n k) : Result m n k :=
  ⟨p.1.y, p.1.dx, p.2.grads.w.grad, p.2.grads.w.main, p.2.grads.b, p.2.cache⟩

theorem plain_refines (ht : TexContracts t) (c : Flags) (plain : c.fp8 = false)
    (a : Inputs m n k) (old : Mat n k) (q : Quantizers m n k) :
    extracted c a old t q =
      project (refStep (batch c a) ⟨⟨⟨old, none⟩, none⟩, none, false⟩) := by
  rw [values_correct ht]
  apply Result.ext <;>
    simp [reference, delta, Flags.quantBwd, Flags.reset, plain, project, refStep, batch,
      referenceOut, Batch.inputGrad, Batch.dB, logicalUpdates, idealWeight,
      spec, W.reset, assignGrad, exactOps, merge, chose, referenceCache, Config.access,
      Batch.access, Access.enabled] <;> grind

theorem refresh_then_reuse {l : ℕ} (ht : TexContracts t) (first next : Flags)
    (a : Inputs m n k) (b : Inputs l n k) (q : Quantizers m n k) (p : Quantizers l n k)
    (old : Mat n k) (same : q.weight a.w = p.weight b.w) :
    let start := extracted {first with fp8 := true, known := true, first := true} a old t q
    let later := {next with fp8 := true, known := true, first := false}
    start.cache = some (p.weight b.w) ∧
      extracted {later with present := true} {b with cached := start.cache.getD 0} start.main t p =
      extracted {later with present := false} b start.main t p := by
  simp [values_correct ht, reference, workspace, chose, same, delta, Flags.quantBwd, Flags.reset]

def extractedLoss (c : Flags) (a : Inputs m n k) (t : Tex n k) (q : Quantizers m n k) :=
  pair a.g (extracted c a 0 t q).y + pair a.r (if c.extra then a.x else 0)

def Result.dot (o : Result m n k) (c : Flags) (u : Mat m k) (v : Mat n k) (z : Vec n) :=
  pair (o.dx.getD 0) u + pair (if c.fuse then o.main else o.dw.getD 0) v +
    ∑ j, o.bias.getD 0 j * z j

def shift (a : Inputs m n k) (u : Mat m k) (v : Mat n k) (z : Vec n) (r : ℝ) :=
  {a with x := fun i l => a.x i l + r * u i l
          w := fun j l => a.w j l + r * v j l
          b := fun j => a.b j + r * z j}

theorem plain_derivative (ht : TexContracts t) (c : Flags) (plain : c.fp8 = false)
    (a : Inputs m n k) (q : Quantizers m n k) (u : Mat m k) (v : Mat n k) (z : Vec n)
    (hx : c.dx = false → u = 0) (hw : c.dw = false → v = 0)
    (hb : c.trainB = false → z = 0) :
    HasDerivAt (fun r => extractedLoss c (shift a u v z r) t q)
      ((extracted c a 0 t q).dot c u v z) 0 := by
  have loss_eq (i : Inputs m n k) :
      extractedLoss c i t q =
        objective ((batch c i).cfg.b false) c.extra i.g i.r 0 i.x i.w i.b := by
    have h := ref_loss (batch c i)
    cases e : c.extra <;>
      simpa [extractedLoss, plain_refines ht c plain, project, refStep, outputLoss,
        batch, referenceOut, chose, e] using h
  simp only [loss_eq]
  rw [plain_refines ht c plain]
  change HasDerivAt _ (pairing (batch c a) (refStep (batch c a) (observe initial)).1
    (refStep (batch c a) (observe initial)).2.grads u v z) (0 : ℝ)
  rw [pairing_correct _ _ _ _ hx hw hb]
  exact derivative (batch c a) u v z

structure Microbatch (n k : ℕ) where
  rows : ℕ
  flags : Flags
  args : Inputs rows n k
  quant : Quantizers rows n k

def Microbatch.writes (b : Microbatch n k) (reset : Bool) : Prop :=
  b.flags.dw = true ∧ b.flags.fuse = true ∧ b.flags.reset = reset

def contribution (b : Microbatch n k) := delta b.flags b.args b.quant

def update (t : Tex n k) (old : Mat n k) (b : Microbatch n k) :=
  (extracted b.flags b.args old t b.quant).main

private theorem accumulate (ht : TexContracts t) (old : Mat n k) (xs : List (Microbatch n k))
    (adds : ∀ b ∈ xs, b.writes false) :
    xs.foldl (update t) old = old + (xs.map contribution).sum := by
  induction xs generalizing old with
  | nil => simp
  | cons b xs ih =>
    obtain ⟨dw, fuse, reset⟩ := adds b (by simp)
    rw [List.foldl_cons, ih _ (fun x h => adds x (List.mem_cons_of_mem _ h))]
    simp [update, values_correct ht, reference, dw, fuse, reset, contribution, add_assoc]

theorem main_grad_sum (ht : TexContracts t) (old : Mat n k) (first : Microbatch n k)
    (xs : List (Microbatch n k)) (reset : first.writes true)
    (adds : ∀ b ∈ xs, b.writes false) :
    (first :: xs).foldl (update t) old = ((first :: xs).map contribution).sum := by
  obtain ⟨dw, fuse, overwrite⟩ := reset
  rw [List.foldl_cons, accumulate ht _ xs adds]
  simp [update, values_correct ht, reference, dw, fuse, overwrite, contribution]

#print axioms values_correct
#print axioms plain_refines
#print axioms refresh_then_reuse
#print axioms plain_derivative
#print axioms main_grad_sum
end LinearValues
