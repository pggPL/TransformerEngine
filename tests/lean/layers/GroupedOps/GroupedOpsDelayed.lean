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

namespace GroupedOps.Delayed

open Correctness

variable {X Y W S : Type} [Add Y] [AddCommGroup W]
  {k : Kernels X Y W S} {c : Config}

abbrev Job (X Y W S : Type) := Params X Y W S × Bool

structure Runtime (X Y W S : Type) where
  value : W
  jobs : List (Job X Y W S)
  hooks : ℕ

def applyJob (k : Kernels X Y W S) (c : Config) (w : W) (job : Job X Y W S) :=
  write k {c with overwrite := job.2} job.1 false w

theorem captured_dispatch (train : c.dw) (fused : c.fuse)
    (old ordinary : W) (prior : Bool) (job : Job X Y W S) :
    let t := trace k {c with overwrite := job.2} {job.1 with main := old} prior ordinary
    t.pending = 1 ∧ t.now.main = old ∧ t.now.dw = none ∧ t.gradAfter = t.grad ∧
      t.hooksAfter = 1 ∧ t.mainAfter = applyJob k c old job := by
  simp [trace, applyJob, write, train, fused]

def account (k : Kernels X Y W S) (c : Config) (s : Runtime X Y W S) :=
  s.jobs.foldl (applyJob k c) s.value

inductive Runs (k : Kernels X Y W S) (c : Config) :
    Runtime X Y W S → List (Job X Y W S) → Runtime X Y W S → Prop
  | done (s) : Runs k c s [] s
  | push {w q h j js out} :
    Runs k c ⟨w, q ++ [j], h⟩ js out → Runs k c ⟨w, q, h⟩ (j :: js) out
  | take {w q h j js out} :
    Runs k c ⟨applyJob k c w j, q, h+1⟩ js out → Runs k c ⟨w, j :: q, h⟩ js out

theorem conservation {s out : Runtime X Y W S} {js : List (Job X Y W S)}
    (run : Runs k c s js out) :
    account k c out = js.foldl (applyJob k c) (account k c s) ∧
      out.hooks + out.jobs.length = s.hooks + s.jobs.length + js.length := by
  induction run with
  | done => exact ⟨rfl, by simp⟩
  | push _ ih =>
    simp [account,List.foldl_append] at ih ⊢
    exact ⟨ih.1, by omega⟩
  | take _ ih =>
    simp [account] at ih ⊢
    exact ⟨ih.1, by omega⟩

theorem run_exists (k : Kernels X Y W S) (c : Config) (s : Runtime X Y W S)
    (js : List (Job X Y W S)) : ∃ out, Runs k c s js out ∧ out.jobs = [] := by
  induction js generalizing s with
  | nil =>
    obtain ⟨w,q,h⟩ := s
    induction q generalizing w h with
    | nil => exact ⟨_, .done _, rfl⟩
    | cons j q ih =>
      obtain ⟨out,run,ok⟩ := ih (applyJob k c w j) (h+1)
      exact ⟨out, .take run, ok⟩
  | cons j js ih =>
    obtain ⟨out,run,ok⟩ := ih ⟨s.value, s.jobs ++ [j], s.hooks⟩
    exact ⟨out, .push run, ok⟩

def updates (p : Params X Y W S) (tail : List (Params X Y W S)) :=
  (p,true) :: tail.map (fun x => (x,false))

def delta (k : Kernels X Y W S) (p : Params X Y W S) := k.nt p.x p.g

theorem flushed {p : Params X Y W S} {tail : List (Params X Y W S)}
    {old : W} {out : Runtime X Y W S}
    (train : c.dw) (fused : c.fuse)
    (run : Runs k c ⟨old,[],0⟩ (updates p tail) out) (finish : out.jobs = []) :
    out.value = ((p :: tail).map (delta k)).sum ∧ out.hooks = tail.length + 1 := by
  obtain ⟨hv,hh⟩ := conservation run
  have x : drain k c false (delta k p) tail =
      delta k p + (tail.map (delta k)).sum :=
    drain_eq k c false (delta k p) tail train (by simp)
  have reset : applyJob k c old (p,true) = delta k p := by
    unfold applyJob
    rw [write_eq k {c with overwrite := true} p false old train (by simp)]
    simp [fused,delta]
  simp [finish,updates] at hh
  refine ⟨?_,hh⟩
  simp only [account,finish,List.foldl_nil,updates,List.foldl_cons,reset,List.foldl_map] at hv
  rw [hv]
  exact x

variable {m n : ℕ} {ops : Kernels (Vec m) (Vec n) (Mat n m) ℝ}

def other (a : Layer m n) (rs : List (Row m n)) (out : Out m n) :=
  (List.zipWith dot out.dx (rs.map Row.u)).sum + dot (out.db.getD 0) a.z +
    (List.zipWith (· * ·) (out.ds.getD []) (rs.map Row.ds)).sum

def observed (ops : Kernels (Vec m) (Vec n) (Mat n m) ℝ) (c : Config) (a : Layer m n)
    (rs : List (Row m n)) (t : ℝ) :=
  (trace ops c (along a rs t) false 0).now

private theorem pair_plus (a b v : Mat n m) :
    pair (a+b) v = pair a v + pair b v := by
  simp [pair,dot,add_mul,Finset.sum_add_distrib]

private theorem derivative_sum (hk : Contract ops matrix)
    (train : c.dw) (fused : c.fuse) (a : Layer m n) (rows : List (List (Row m n))) :
    HasDerivAt (fun t => (rows.map fun rs => loss rs (observed ops c a rs t).y).sum)
      (pair ((rows.map (fun rs => along a rs 0)).map (delta ops)).sum a.v +
       (rows.map fun rs => other a rs (observed ops c a rs 0)).sum) 0 := by
  induction rows with
  | nil =>
    simp [pair,dot]
    exact hasDerivAt_const _ _
  | cons rs tail ih =>
    have step := delayed_derivative c hk a rs (by simp [train]) false 0
    have hg : weightGrad c a (normalized c (trace ops c (along a rs 0) false 0)) =
        delta ops (along a rs 0) := by
      rw [(pop ops c _ false 0).1]
      cases ho : c.overwrite <;> simp [weightGrad,grouped,delta,train,fused,ho,along]
    unfold delivered at step
    rw [hg] at step
    convert step.fun_add ih using 1
    · simp [observed]
    · simp only [other, observed, normalized, List.map_cons, List.sum_cons, pair_plus]
      ring

theorem run_derivative (hk : Contract ops matrix) (train : c.dw) (fused : c.fuse)
    (a : Layer m n) (first : List (Row m n)) (tail : List (List (Row m n)))
    (out : Runtime (Vec m) (Vec n) (Mat n m) ℝ)
    (run : Runs ops c ⟨a.old,[],0⟩
      (updates (along a first 0) (tail.map fun rs => along a rs 0)) out)
    (finish : out.jobs = []) :
    HasDerivAt (fun t => ((first :: tail).map fun rs => loss rs (observed ops c a rs t).y).sum)
      (pair out.value a.v +
       ((first :: tail).map fun rs => other a rs (observed ops c a rs 0)).sum) 0 := by
  rw [(flushed train fused run finish).1]
  exact derivative_sum hk train fused a (first :: tail)

abbrev MatrixJob (m n : ℕ) := Job (Vec m) (Vec n) (Mat n m) ℝ

theorem rounding (train : c.dw) (fused : c.fuse)
    {old : Mat n m} {js : List (MatrixJob m n)}
    {out : Runtime (Vec m) (Vec n) (Mat n m) ℝ}
    (run : Runs ops c ⟨old,[],0⟩ js out) (finish : out.jobs = [])
    (i : Fin n) (j : Fin m) (approx : Mat n m → MatrixJob m n → Mat n m)
    (err : MatrixJob m n → ℝ)
    (step : ∀ w job, |approx w job i j - applyJob ops c w job i j| ≤ err job) :
    |js.foldl approx old i j - out.value i j| ≤ (js.map err).sum := by
  have localBound (w base : Mat n m) (job : MatrixJob m n) :
      |approx w job i j - applyJob ops c base job i j| ≤
      err job + |w i j - base i j| := by
    refine (abs_sub_le _ (applyJob ops c w job i j) _).trans (add_le_add (step w job) ?_)
    unfold applyJob
    simp only [write_eq ops { c with overwrite := job.2 } _ false _ train (by simp)]
    cases job.2 <;> simp [fused]
  have bound (jobs : List (MatrixJob m n)) (w base : Mat n m) :
      |jobs.foldl approx w i j - jobs.foldl (applyJob ops c) base i j| ≤
        |w i j - base i j| + (jobs.map err).sum := by
    induction jobs generalizing w base with
    | nil => simp
    | cons h t ih =>
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      refine (ih _ _).trans ?_
      rw [← add_assoc,add_comm |w i j - base i j|]
      exact add_le_add (localBound w base h) le_rfl
  have hv := (conservation run).1
  simp [account,finish] at hv
  rw [hv]
  simpa using bound js old old

#print axioms captured_dispatch
#print axioms conservation
#print axioms run_exists
#print axioms flushed
#print axioms run_derivative
#print axioms rounding
end GroupedOps.Delayed
