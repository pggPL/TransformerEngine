-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsDelayed

namespace GroupedOps.Delayed

variable {X Y W S : Type} [Add Y] [AddCommGroup W]
  (k : Kernels X Y W S) (c : Config) (p : Params X Y W S)

def normalized (c : Config) (t : Trace X Y W S) : Result X Y W S :=
  { t.now with
    main := t.mainAfter
    dw := if c.dw && !c.fuse then t.gradAfter.map (· - t.grad.getD 0) else none }

theorem enqueue (prior : Bool) (old : W) :
    let t := trace k c p prior old
    t.now = { grouped k c p with dw := none, main := p.main } ∧
    t.grad = (if prior then some old else none) ∧ t.hooks = 0 ∧
    t.pending = (if c.dw then 1 else 0) := by
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem pop (prior : Bool) (old : W) :
    let t := trace k c p prior old
    normalized c t = grouped k c p ∧ t.remaining = 0 ∧
    t.hooksAfter = t.pending ∧ t.secondPop = t.hooksAfter ∧
    (c.fuse ∨ ¬c.dw → t.gradAfter = t.grad) := by
  cases h : c.dw <;> cases f : c.fuse <;> cases prior <;>
    simp [normalized, trace, grouped, f, h]

open Correctness

theorem delayed_derivative {m n : ℕ} {ops : Kernels (Vec m) (Vec n) (Mat n m) ℝ}
    (hk : Contract ops matrix) (a : Layer m n) (rs : List (Row m n))
    (hw : c.dw = false → a.v = 0) (prior : Bool) (old : Mat n m) :
    HasDerivAt (fun t => loss rs (trace ops c (along a rs t) prior old).now.y)
      (delivered c a rs (normalized c (trace ops c (along a rs 0) prior old))) 0 := by
  rw [(pop ops c _ prior old).1]
  exact grouped_derivative hk c a rs hw

def write (batch : Bool) (old : W) :=
  let step := { p with main := old }
  let delayed := trace k c step true old
  if batch then (batched k c step).main
  else if c.fuse then delayed.mainAfter else delayed.gradAfter.getD 0

theorem write_eq (batch : Bool) (old : W) (dw : c.dw) (ok : batch → c.fuse) :
    write k c p batch old = (if c.fuse && c.overwrite then 0 else old) + k.nt p.x p.g := by
  cases batch <;> cases h : c.fuse <;> cases e : c.overwrite <;>
    simp [write, trace, batched, h, dw, e] at ok ⊢

def drain (batch : Bool) (old : W) (jobs : List (Params X Y W S)) :=
  jobs.foldl (fun w j => write k { c with overwrite := false } j batch w) old

theorem drain_append (batch : Bool) (old : W) (front back : List (Params X Y W S)) :
    drain k c batch old (front ++ back) = drain k c batch (drain k c batch old front) back :=
  List.foldl_append

theorem drain_eq (batch : Bool) (old : W) (jobs : List (Params X Y W S))
    (dw : c.dw) (ok : batch → c.fuse) :
    drain k c batch old jobs = old + (jobs.map fun j => k.nt j.x j.g).sum := by
  induction jobs generalizing old with
  | nil => simp [drain]
  | cons j js ih =>
    change drain k c batch (write k { c with overwrite := false } j batch old) js = _
    rw [ih, write_eq k { c with overwrite := false } j batch old dw ok]
    simp [add_assoc]

theorem microbatches [Zero Y] {r : Linear X Y W S} (hk : Contract k r)
    (batch : Bool) (old : W) (jobs : List (Params X Y W S))
    (dw : c.dw) (ok : batch → c.fuse) :
    drain k c batch (write k c p batch old) jobs =
      (if c.fuse && c.overwrite then 0 else old) +
      ((p :: jobs).map fun j => (j.g.zipWith r.outer j.x).sum).sum := by
  rw [drain_eq k c batch _ _ dw ok, write_eq k c p batch old dw ok]
  simp [hk.nt, add_assoc]

#print axioms enqueue
#print axioms pop
#print axioms delayed_derivative
#print axioms write_eq
#print axioms drain_append
#print axioms microbatches
end GroupedOps.Delayed
