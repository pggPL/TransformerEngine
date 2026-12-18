-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPFifo

namespace NormMLP.Fifo

structure Mode where
  fuse : Bool
  bias : Bool

structure Batch (W B : Type) where
  w1 : W
  w2 : W
  b1 : B
  b2 : B
  first : Bool
  force1 : Bool
  force2 : Bool

structure Buffers (W B : Type) where
  grad : Grad W B
  main1 : W
  main2 : W
  hooks : Nat

structure State (W B T : Type) where
  buffers : Buffers W B
  pending : List T

inductive Action (W B : Type)
  | submit : Batch W B → Action W B
  | collect

variable {W B : Type} [AddCommMonoid W] [AddCommMonoid B]

abbrev Physical (W B : Type) := State W B (Job W B)
abbrev Logical (W B : Type) := State W B (Batch W B)

def encode (m : Mode) (x : Batch W B) (w1 w2 : Bool := true) : List (Job W B) :=
  let t := push w1 w2 m.fuse x.first x.force1 x.force2
  t.1.map fun
  | .fc1 => ⟨.fc1, t.2.1, x.w1, x.b1⟩
  | .fc2 => ⟨.fc2, t.2.2, x.w2, x.b2⟩

def launch (s : Buffers W B) (j : Job W B) : Buffers W B :=
  let apply (old : W) := match j.write with
    | .assign => j.w
    | .add => old + j.w
    | .keep => old
  match j.side with
  | .fc1 => {s with main1 := apply s.main1}
  | .fc2 => {s with main2 := apply s.main2}

def pop (m : Mode) (s : Physical W B) : Option (Physical W B) :=
  match s.pending with
  | a :: b :: tail =>
    let buffers := launch (launch s.buffers a) b
    some ⟨{buffers with
      grad := writeBack m.fuse m.bias buffers.grad a b
      hooks := buffers.hooks + 1}, tail⟩
  | _ => none

def step (m : Mode) (s : Physical W B) : Action W B → Option (Physical W B)
  | .submit b => some {s with pending := s.pending ++ encode m b}
  | .collect => pop m s

def accrue {A : Type} [AddCommMonoid A] (old : Option A) (delta : A) :=
  some (old.getD 0 + delta)

def commit (m : Mode) (s : Buffers W B) (x : Batch W B) : Buffers W B :=
  let w (a : Option W) (v : W) := if m.fuse then a else accrue a v
  let b (a : Option B) (v : B) := if m.bias then accrue a v else a
  let main (old v : W) (force : Bool) :=
    if m.fuse then (if x.first || force then v else old + v) else old
  { grad := ⟨w s.grad.w1 x.w1, w s.grad.w2 x.w2, b s.grad.b1 x.b1, b s.grad.b2 x.b2⟩
    main1 := main s.main1 x.w1 x.force1
    main2 := main s.main2 x.w2 x.force2
    hooks := s.hooks + 1 }

def reference (m : Mode) (s : Logical W B) : Action W B → Option (Logical W B)
  | .submit b => some {s with pending := s.pending ++ [b]}
  | .collect => match s.pending with
    | [] => none
    | b :: tail => some ⟨commit m s.buffers b, tail⟩

def unpack (m : Mode) (s : Logical W B) : Physical W B :=
  ⟨s.buffers, s.pending.flatMap (fun x => encode m x)⟩

omit [AddCommMonoid W] [AddCommMonoid B] in
theorem order (m : Mode) (x : Batch W B) (w1 w2 : Bool) :
    (encode m x w1 w2).map Job.side =
      (if w2 then [.fc2] else []) ++ (if w1 then [.fc1] else []) := by
  cases w1 <;> cases w2 <;> rfl

theorem writes (m : Mode) (g : Grad W B) (x y : Job W B) :
    writeBack m.fuse m.bias g x y =
      ⟨if m.fuse then g.w1 else accrue g.w1 y.w,
       if m.fuse then g.w2 else accrue g.w2 x.w,
       if m.bias then accrue g.b1 y.b else g.b1,
       if m.bias then accrue g.b2 x.b else g.b2⟩ := by
  rcases g with ⟨a,b,c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> simp [writeBack, accrue]

theorem one (m : Mode) (s : Logical W B) (e : Action W B) :
    step m (unpack m s) e = (reference m s e).map (unpack m) := by
  rcases s with ⟨buf, pending⟩
  cases e with
  | submit x => simp [step, reference, unpack]
  | collect =>
    cases pending with
    | nil => rfl
    | cons x tail =>
      simp only [step, reference, unpack, List.flatMap_cons, encode, push, ↓reduceIte,
        List.map_cons, List.map_nil, List.cons_append, List.nil_append, pop, writes,
        Option.map_some]
      cases f : m.fuse <;> simp [launch, commit, f]
      split_ifs <;> simp_all

def run {S : Type} (next : S → Action W B → Option S) (s : S) :
    List (Action W B) → Option S
  | [] => some s
  | e :: rest => (next s e).bind (fun t => run next t rest)

theorem fifo (m : Mode) (s : Logical W B) (es : List (Action W B)) :
    run (step m) (unpack m s) es = (run (reference m) s es).map (unpack m) := by
  induction es generalizing s with
  | nil => rfl
  | cons e es ih =>
    simp only [run, one]
    cases reference m s e <;> simp [ih]

def finish (m : Mode) (s : Logical W B) := s.pending.foldl (commit m) s.buffers

def contributions (m : Mode) (s : Buffers W B) (events : List (Action W B)) :=
  events.foldl (fun u e => match e with
    | .submit b => commit m u b
    | .collect => u) s

theorem fold (m : Mode) (s t : Logical W B) (es : List (Action W B))
    (ok : run (reference m) s es = some t) :
    finish m t = contributions m (finish m s) es := by
  induction es generalizing s with
  | nil =>
    simp [run] at ok
    subst t
    rfl
  | cons e es ih =>
    cases e with
    | submit b =>
      simp only [run, reference, Option.bind_some] at ok
      rw [ih _ ok]
      simp [finish, contributions]
    | collect =>
      cases h : s.pending with
      | nil => simp [run, reference, h] at ok
      | cons x tail =>
        simp only [run, reference, h, Option.bind_some] at ok
        rw [ih _ ok]
        simp [finish, contributions, h]

theorem complete (m : Mode) (s : Buffers W B) (es : List (Action W B)) (z : Buffers W B)
    (legal : run (reference m) ⟨s, []⟩ es = some ⟨z, []⟩) :
    run (step m) ⟨s, []⟩ es = some ⟨contributions m s es, []⟩ := by
  have h := fifo m ⟨s, []⟩ es
  rw [legal] at h
  have same := fold m _ _ es legal
  simp [finish] at same
  subst z
  exact h

theorem misdirected (s : Buffers W B) (a b : Batch W B) (first : Bool)
    (empty : s.grad.w1 = none ∧ s.grad.w2 = none) :
    let m : Mode := ⟨false, false⟩
    let bad := encode m a first (!first) ++ encode m b first (!first)
    ∃ t, pop m ⟨s, bad⟩ = some t ∧
      t.buffers.grad.w1 = some (if first then b.w1 else b.w2) ∧
      t.buffers.grad.w2 = some (if first then a.w1 else a.w2) ∧
      t.buffers.hooks = s.hooks + 1 ∧ pop m t = none := by
  cases first <;> simp [encode, push, pop, launch, writeBack, empty.1, empty.2]

theorem one_pair_iff (s : Buffers W B) (a b : Batch W B) (m : Mode) (w1 w2 : Bool) :
    let jobs := encode m a w1 w2 ++ encode m b w1 w2
    (∃ t, pop m ⟨s, jobs⟩ = some t ∧ pop m t = none) ↔ w1 ≠ w2 := by
  cases w1 <;> cases w2 <;> simp [encode, push, pop]

#print axioms one_pair_iff
#print axioms order
#print axioms writes
#print axioms one
#print axioms fifo
#print axioms fold
#print axioms complete
#print axioms misdirected
end NormMLP.Fifo
