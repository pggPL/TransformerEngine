-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LinearMath

namespace Joint
open LinearState

variable {A D : Type} [AddCommMonoid D]

def merge : Option D → Option D → Option D
  | none, b => b
  | a, none => a
  | some a, some b => some (a + b)

theorem merge_assoc (a b c : Option D) :
    merge (merge a b) c = merge a (merge b c) := by
  cases a <;> cases b <;> cases c <;> simp [merge, add_assoc]

theorem merge_swap (a b c : Option D) :
    merge (merge a b) c = merge (merge a c) b := by
  cases a <;> cases b <;> cases c <;> simp [merge] <;> ac_rfl

structure Grads (A D : Type) where
  w : Buffers A
  b : Option D

structure Job (A D : Type) where
  write : Buffers A → Buffers A
  bias : Option D

structure Pending (A D : Type) where
  grads : Grads A D
  fifo : List (Job A D)

def commit (s : Grads A D) (j : Job A D) : Grads A D :=
  ⟨j.write s.w, merge s.b j.bias⟩

def addBias (s : Grads A D) (v : Option D) : Grads A D :=
  {s with b := merge s.b v}

def drain (s : Pending A D) : Grads A D := s.fifo.foldl commit s.grads

def pop (s : Pending A D) : Option (Pending A D) :=
  match s.fifo with
  | [] => none
  | job :: rest => some ⟨commit s.grads job, rest⟩

def submit (s : Pending A D) (early : Option D) (job : Job A D) (delay : Bool) :
    Pending A D :=
  let now := addBias s.grads early
  if delay then ⟨now, s.fifo ++ [job]⟩ else ⟨commit now job, s.fifo⟩

theorem pop_correct (s t : Pending A D) (h : pop s = some t) :
    drain t = drain s ∧ t.fifo.length + 1 = s.fifo.length := by
  rcases s with ⟨buf, _ | ⟨a, tail⟩⟩
  · simp [pop] at h
  · simp [pop] at h
    subst t
    simp [drain]

theorem fold_bias (jobs : List (Job A D)) (s : Grads A D) (b : Option D) :
    jobs.foldl commit (addBias s b) = addBias (jobs.foldl commit s) b := by
  induction jobs generalizing s with
  | nil => rfl
  | cons j rest ih =>
    have step : commit (addBias s b) j = addBias (commit s j) b := by
      simp only [commit, addBias, merge_swap s.b b j.bias]
    rw [List.foldl_cons, step, ih, List.foldl_cons]

theorem submit_correct (s : Pending A D) (b : Option D) (j : Job A D) (delay : Bool)
    (order : delay = false → s.fifo = [] ∨ j.write = id) :
    drain (submit s b j delay) = ⟨j.write (drain s).w, merge (drain s).b (merge b j.bias)⟩ := by
  cases delay with
  | true =>
    simp only [submit, ↓reduceIte, drain, List.foldl_append, List.foldl_cons, List.foldl_nil,
      fold_bias]
    simp only [commit, addBias, merge_assoc]
  | false =>
    rcases order rfl with empty | idle
    · simp [submit, drain, empty, commit, addBias, merge_assoc]
    · have step : commit (addBias s.grads b) j = addBias s.grads (merge b j.bias) := by
        simp [commit, addBias, idle, merge_assoc]
      simp only [submit, Bool.false_eq_true, ↓reduceIte, step, drain, fold_bias]
      simp only [idle, id_eq, addBias]

#print axioms pop_correct
#print axioms submit_correct


def storeWeight (c : Config) (op : Ops A) (d : A) (s : Buffers A) :=
  let (buf, acc, ret, set, add) := selectW c s.grad.isSome
  if buf then { s with main := if acc then op.fusedAdd s.main d else d }
  else if ret then assignGrad op s d
  else if set then { s with grad := some d }
  else if add then { s with grad := s.grad.map (fun old => op.gradAdd old d) }
  else s

def idealWeight (c : Config) (op : Ops A) (d : A) : Buffers A → Buffers A :=
  fun s => spec op s ⟨c.w, d⟩

theorem store_correct {c : Config} (ok : c.w.dist = false) (op : Ops A) (d : A) :
    storeWeight c op d = idealWeight c op d := by
  funext s
  have hw := weight_delivery c s.grad.isSome ok
  unfold storeWeight
  rw [hw]
  cases dw : c.w.dw <;> cases f : c.w.fuse <;> cases dt : c.w.delay <;> cases pr : s.grad <;>
    simp [idealWeight, spec, dw, f, pr, assignGrad] <;> split <;> simp_all

def chose {α : Type} (flag : Bool) (v : α) : Option α := if flag then some v else none

def biasAtPop (c : Config) (d : D) (old : Option D) : Option D :=
  let (set, add) := writeB c old.isSome
  if set then some d else if add then old.map (· + d) else old

theorem bias_write (c : Config) (d : D) (old : Option D) :
    biasAtPop c d old = merge old (chose (laterB c) d) := by
  unfold biasAtPop
  rw [(delayed_bias c old.isSome).1]
  cases old <;> cases laterB c <;> simp [chose, merge]

def actualUpdates (c : Config) (op : Ops A) (dw : A) (db : D)
    (s : Pending A D) : Pending A D :=
  let job : Job A D := ⟨storeWeight c op dw, chose (laterB c) db⟩
  submit s (chose (nowB c) db) job (scheduled c).2.1

def logicalUpdates (c : Config) (op : Ops A) (dw : A) (db : D)
    (s : Grads A D) : Grads A D :=
  ⟨idealWeight c op dw s.w, merge s.b (chose (c.bias && c.trainB) db)⟩

def Ordered (c : Config) (s : Pending A D) : Prop :=
  c.w.dw = true → c.w.delay = false → s.fifo = []

theorem updates_correct {c : Config} (ok : c.w.dist = false) (op : Ops A)
    (dw : A) (db : D) (s : Pending A D) (ord : Ordered c s) :
    drain (actualUpdates c op dw db s) = logicalUpdates c op dw db (drain s) := by
  have hb := bias_delivery c
  have pairB : merge (chose (nowB c) db) (chose (laterB c) db) =
      chose (c.bias && c.trainB) db := by
    have once := (delayed_bias c false).2.2
    rw [← hb]
    cases hn : nowB c <;> cases hl : laterB c <;> simp [merge, chose]
    grind
  unfold actualUpdates
  rw [store_correct ok, schedule, submit_correct]
  · simp only [logicalUpdates, pairB]
  · intro hn
    cases hw : c.w.dw
    · right
      funext a
      simp [idealWeight, spec, hw]
    · exact Or.inl (ord hw (by simpa [hw] using hn))

theorem no_early_write (c : Config) (op : Ops A) (dw : A) (db : D)
    (s : Pending A D) (w : c.w.dw = true) (d : c.w.delay = true) :
    let t := actualUpdates c op dw db s
    t.grads.w = s.grads.w ∧ t.fifo.length = s.fifo.length + 1 := by
  simp [actualUpdates, schedule, w, d, submit, addBias]

#print axioms store_correct
#print axioms bias_write
#print axioms updates_correct
#print axioms no_early_write
end Joint
