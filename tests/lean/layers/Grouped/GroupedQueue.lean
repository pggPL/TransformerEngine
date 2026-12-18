-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedQueue

namespace GroupedQueue

abbrev Job (A : Type) := Flags × A

structure State (A : Type) where
  buffer : A
  pending : List (Job A)
  hooks : Nat

variable {A : Type} [Add A]

def commit (prev : A) (job : Job A) :=
  if job.1.fuse && (job.1.first || job.1.overwrite) then job.2 else prev + job.2

theorem physical_write (c : Flags) (prev update : A) :
    write c prev update = commit prev (c, update) := by
  cases c with
  | mk fuse first overwrite => cases fuse <;> cases first <;> cases overwrite <;> rfl

def logical (s : State A) := s.pending.foldl commit s.buffer

def submit (s : State A) (j : Job A) := { s with pending := s.pending ++ [j] }

def drain (s : State A) : State A :=
  match s.pending with
  | [] => s
  | j :: jobs => ⟨write j.1 s.buffer j.2, jobs, s.hooks + 1⟩

theorem enqueue (s : State A) (j : Job A) :
    (submit s j).buffer = s.buffer ∧ logical (submit s j) = commit (logical s) j := by
  simp [logical, submit, List.foldl_append]

theorem drain_preserves (s : State A) : logical (drain s) = logical s := by
  cases s with
  | mk b pending hooks => cases pending <;> simp [logical, drain, physical_write]

def run (s : State A) : Option (Job A) → State A
  | some j => submit s j
  | none => drain s

theorem schedule (s : State A) (events : List (Option (Job A))) :
    logical (events.foldl run s) = (events.filterMap id).foldl commit (logical s) := by
  induction events generalizing s with
  | nil => rfl
  | cons event events ih =>
    cases event <;> simp [ih, run, drain_preserves, (enqueue _ _).2]

theorem flush (s : State A) :
    let final := (List.replicate s.pending.length (none : Option (Job A))).foldl run s
    final.pending = [] ∧ final.buffer = logical s ∧ final.hooks = s.hooks + s.pending.length := by
  cases s with
  | mk buffer pending hooks =>
    induction pending generalizing buffer hooks with
    | nil => exact ⟨rfl,rfl,rfl⟩
    | cons j jobs ih =>
      simpa [logical, List.replicate_succ, run, drain, physical_write, Nat.add_assoc,
        Nat.add_comm 1] using ih (commit buffer j) (hooks+1)

open GroupedDerivative TEGrouped
noncomputable section

variable {e n k : Nat}

def jobs (a : Batch e n k) (rest : List (Batch e n k)) (i : Fin e) : List (Job (W n k)) :=
  (⟨true, true, false⟩, a.update i) ::
    rest.map fun b => (⟨true, false, false⟩, b.update i)

def deferred (p : P e n k) (a : Batch e n k) (rest : List (Batch e n k)) (i : Fin e) :=
  let work : State (W n k) := ⟨p.main i, jobs a rest i, 0⟩
  (List.replicate work.pending.length (none : Option (Job (W n k)))).foldl run work

theorem deferred_eq (p : P e n k) (a : Batch e n k) (rest : List (Batch e n k)) (i : Fin e) :
    (deferred p a rest i).buffer = ((a::rest).map fun b => b.update i).sum := by
  have fold (bs : List (Batch e n k)) (init : W n k) :
      (bs.map fun b => ((⟨true,false,false⟩ : Flags), b.update i)).foldl commit init =
        init + (bs.map fun b => b.update i).sum := by
    induction bs generalizing init with
    | nil => simp
    | cons b tail ih => simp [ih, commit, add_assoc]
  unfold deferred
  rw [(flush _).2.1]
  simp [logical, jobs, fold, commit]

theorem deferred_derivative {ops : Ops n k} (hk : Contract ops exactRows)
    (c : Config) (p : P e n k) (v : Fin e → W n k)
    (a : Batch e n k) (rest : List (Batch e n k)) :
    HasDerivAt (fun t => ∑ i, ((a :: rest).map (expertObjective ops c p v i t)).sum)
      (∑ i, TELinear.pair (deferred p a rest i).buffer (v i)) 0 := by
  simpa only [deferred_eq, main_grad_sum hk] using minibatch_derivative hk c p v a rest

end
#print axioms physical_write
#print axioms enqueue
#print axioms drain_preserves
#print axioms schedule
#print axioms flush
#print axioms deferred_derivative
end GroupedQueue

namespace GroupedRounding
open GroupedQueue GroupedDerivative
noncomputable section

structure Arithmetic (e n k : Nat) where
  product : Batch e n k → Fin e → W n k
  add : Fin e → W n k → W n k → W n k

variable {e n k : Nat} (op : Arithmetic e n k) (i : Fin e)

structure Buffer (_op : Arithmetic e n k) (_i : Fin e) where
  value : W n k

instance : Add (Buffer op i) where
  add a b := ⟨op.add i a.value b.value⟩

def job (first : Bool) (a : Batch e n k) : Job (Buffer op i) :=
  (⟨true, first, false⟩, ⟨op.product a i⟩)

def pending (a : Batch e n k) (rest : List (Batch e n k)) :=
  job op i true a :: rest.map (job op i false)

def result (initial : W n k) (events : List (Option (Job (Buffer op i)))) :=
  let work := events.foldl run ⟨⟨initial⟩, [], 0⟩
  let final := (List.replicate work.pending.length none).foldl run work
  final.buffer.value

def step (current : W n k) (b : Batch e n k) :=
  op.add i current (op.product b i)

theorem buffer_eq (initial : W n k) (events : List (Option (Job (Buffer op i))))
    (a : Batch e n k) (rest : List (Batch e n k))
    (order : events.filterMap id = pending op i a rest) :
    result op i initial events = rest.foldl (step op i) (op.product a i) := by
  have fold (bs : List (Batch e n k)) (x : Buffer op i) :
      ((bs.map (job op i false)).foldl commit x).value = bs.foldl (step op i) x.value := by
    induction bs generalizing x with
    | nil => rfl
    | cons b tail ih => rw [List.map_cons, List.foldl_cons, List.foldl_cons, ih]; rfl
  dsimp only [result]
  rw [(flush _).2.1, schedule, order, pending, List.foldl_cons, fold]
  rfl

variable (j : Fin n) (l : Fin k)
variable (productError addError : Batch e n k → W n k)

def Within : W n k → List (Batch e n k) → Prop
  | _, [] => True
  | acc, b :: bs =>
    |op.product b i j l - b.update i j l| ≤ productError b j l ∧
    |step op i acc b j l - (acc j l + op.product b i j l)| ≤ addError b j l ∧
    Within (step op i acc b) bs

def budget (b : Batch e n k) := productError b j l + addError b j l

theorem tail_error (acc target : W n k) (bs : List (Batch e n k))
    (localBounds : Within op i j l productError addError acc bs) :
    |(bs.foldl (step op i) acc) j l - (target + (bs.map (·.update i)).sum) j l| ≤
      |acc j l - target j l| + (bs.map (budget j l productError addError)).sum := by
  induction bs generalizing acc target with
  | nil => simp
  | cons b rest ih =>
    rw [Within] at localBounds
    have tail := ih (step op i acc b) (target + b.update i) localBounds.2.2
    have bound : |step op i acc b j l - (target + b.update i) j l| ≤
        |acc j l - target j l| + budget j l productError addError b := by
      refine (abs_sub_le _ (acc j l + op.product b i j l) _).trans ?_
      have mid := abs_sub_le (acc j l + op.product b i j l)
        (target j l + op.product b i j l) (target j l + b.update i j l)
      simp only [add_sub_add_right_eq_sub, add_sub_add_left_eq_sub] at mid
      rw [Pi.add_apply, budget, ← add_assoc, add_comm _ (addError b j l)]
      exact add_le_add localBounds.2.1 (mid.trans (add_le_add le_rfl localBounds.1))
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, ← add_assoc]
    exact tail.trans (add_le_add bound le_rfl)

theorem main_grad_error {ops : Ops n k} (hk : TEGrouped.Contract ops exactRows)
    (c : TEGrouped.Config) (p : P e n k) (a : Batch e n k) (rest : List (Batch e n k))
    (events : List (Option (Job (Buffer op i))))
    (order : events.filterMap id = pending op i a rest)
    (base : |op.product a i j l - a.update i j l| ≤ productError a j l)
    (bounds : Within op i j l productError addError (op.product a i) rest) :
    let exact := rest.foldl (fusedStep ops c false) (fusedStep ops c true p a)
    |result op i (p.main i) events j l - exact.main i j l| ≤
      productError a j l + (rest.map (budget j l productError addError)).sum := by
  dsimp only
  rw [buffer_eq op i _ events a rest order, main_grad_sum hk, List.map_cons, List.sum_cons]
  exact (tail_error op i j l productError addError _ (a.update i) rest bounds).trans
    (add_le_add base le_rfl)

end
#print axioms buffer_eq
#print axioms main_grad_error
end GroupedRounding
