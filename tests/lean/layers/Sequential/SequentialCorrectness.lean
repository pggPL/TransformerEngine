-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSequentialCorrectness
import Mathlib.Algebra.Group.Basic

namespace TESequential

variable {A B T R S : Type}

def ports (p : Children A B T) : Group A B → Nat
  | .inl ops => p.arity ops
  | .inr _ => 0

def required (p : Children A B T) (gs : List (Group A B)) := (gs.map (ports p)).sum

private theorem fused_step (p : Children A B T) (s : State T) (ops : List A) :
    let r := p.fused ops s.x (s.inputs.take (p.arity ops))
    pyStep p s (.inl ops) = ⟨r.1, s.inputs.drop (p.arity ops), s.outputs ++ r.2⟩ := by
  simp only [pyStep]
  split <;> simp_all

section Adjoint
variable [AddCommMonoid R]

def dot (pair : T → T → R) : List T → List T → R
  | g :: gs, x :: xs => pair g x + dot pair gs xs
  | _, _ => 0

private theorem dot_append (pair : T → T → R) (as bs xs ys : List T)
    (len : as.length = xs.length) :
    dot pair (as ++ bs) (xs ++ ys) = dot pair as xs + dot pair bs ys := by
  induction as generalizing xs with
  | nil => cases xs <;> simp_all [dot]
  | cons a as ih => cases xs <;> simp_all [dot, add_assoc]

def pairing (pair : T → T → R) (g x : State T) :=
  pair g.x x.x + dot pair g.inputs x.inputs + dot pair g.outputs x.outputs

abbrev Weights (A B T R : Type) := Group A B → T → List T → R

structure Adjoint (f p : Children A B T) (pair : T → T → R) (w : Weights A B T R) : Prop where
  plain : ∀ b x g, pair g (f.plain b x) = pair (p.plain b g) x + w (.inr b) g []
  outputs : ∀ os x xs, xs.length = f.arity os → (f.fused os x xs).2.length = p.arity os
  inputs : ∀ os g gs, gs.length = p.arity os → (p.fused os g gs).2.length = f.arity os
  fused : ∀ os x xs g gs, xs.length = f.arity os → gs.length = p.arity os →
    let y := f.fused os x xs
    let d := p.fused os g gs
    pair g y.1 + dot pair gs y.2 =
      pair d.1 x + dot pair d.2 xs + w (.inl os) g gs

def weight (p : Children A B T) (w : Weights A B T R) (op : Group A B) (g : State T) :=
  w op g.x (g.outputs.drop (g.outputs.length - ports p op))

variable {f p : Children A B T} {pair : T → T → R} {w : Weights A B T R}

private theorem one_adjoint (h : Adjoint f p pair w) (op : Group A B) (s g : State T)
    (enough : ports f op ≤ s.inputs.length)
    (arity : g.outputs.length = (pyStep f s op).outputs.length) :
    (pullStep p g op).outputs.length = s.outputs.length ∧
    (pullStep p g op).inputs.length = ports f op + g.inputs.length ∧
    pairing pair g (pyStep f s op) =
      pairing pair (pullStep p g op) s + weight p w op g := by
  cases op with
  | inr b =>
    change g.outputs.length = s.outputs.length at arity
    refine ⟨arity, by simp [pullStep, ports], ?_⟩
    simp [pairing, pyStep, weight, ports, pullStep, h.plain, add_comm, add_left_comm]
  | inl os =>
    change f.arity os ≤ s.inputs.length at enough
    have inLen : (s.inputs.take (f.arity os)).length = f.arity os :=
      by simp [Nat.min_eq_left enough]
    have n := h.outputs os s.x _ inLen
    rw [fused_step] at arity ⊢
    simp only [List.length_append, n] at arity
    have split : g.outputs.length - p.arity os = s.outputs.length := by omega
    have outLen : (g.outputs.drop s.outputs.length).length = p.arity os := by
      rw [List.length_drop, arity]; omega
    have headLen : (g.outputs.take s.outputs.length).length = s.outputs.length := by
      rw [List.length_take]; omega
    have dLen := h.inputs os g.x _ outLen
    have step := h.fused os s.x _ g.x _ inLen outLen
    simp only [pullStep, split, List.length_append, headLen, dLen, ports, weight, pairing,
      true_and]
    have left := dot_append pair (g.outputs.take s.outputs.length)
      (g.outputs.drop s.outputs.length) s.outputs
      (f.fused os s.x (s.inputs.take (f.arity os))).2 headLen
    have right := dot_append pair (p.fused os g.x (g.outputs.drop s.outputs.length)).2
      g.inputs (s.inputs.take (f.arity os)) (s.inputs.drop (f.arity os)) (dLen.trans inLen.symm)
    rw [List.take_append_drop] at left right
    rw [left, right]
    exact (by
      refine Eq.trans ?_ (Eq.trans (congrArg (fun z =>
        z + (dot pair g.inputs (s.inputs.drop (f.arity os)) +
        dot pair (g.outputs.take s.outputs.length) s.outputs)) step) ?_)
      all_goals simp only [add_comm, add_left_comm, add_assoc])

def parameterPair (p : Children A B T) (w : Weights A B T R) (g : State T) :
    List (Group A B) → R
  | [] => 0
  | op :: gs => weight p w op (gs.reverse.foldl (pullStep p) g) + parameterPair p w g gs

theorem reverse_chain (h : Adjoint f p pair w) (groups : List (Group A B)) (s g : State T)
    (enough : required f groups ≤ s.inputs.length)
    (arity : g.outputs.length = (groups.foldl (pyStep f) s).outputs.length) :
    let back := groups.reverse.foldl (pullStep p) g
    back.outputs.length = s.outputs.length ∧
    back.inputs.length = required f groups + g.inputs.length ∧
    pairing pair g (groups.foldl (pyStep f) s) =
      pairing pair back s + parameterPair p w g groups := by
  induction groups generalizing s with
  | nil => simp [required, parameterPair]; exact arity
  | cons op gs ih =>
    have bound : ports f op + required f gs ≤ s.inputs.length := by simpa [required] using enough
    have len : (pyStep f s op).inputs.length = s.inputs.length - ports f op := by
      cases op with
      | inl os => rw [fused_step]; simp [ports]
      | inr b => simp [pyStep, ports]
    obtain ⟨out, ins, adj⟩ := ih (pyStep f s op) (by rw [len]; omega) arity
    obtain ⟨out', ins', adj'⟩ := one_adjoint h op s _ (by omega) out
    simp only [List.reverse_cons, List.foldl_append, List.foldl_cons, List.foldl_nil,
      out', ins', ins, adj, adj', parameterPair, true_and, add_assoc]
    simp [required, Nat.add_assoc]

theorem sequential_adjoint {m : Model A B T} (hf : Contracts f m) (h : Adjoint f p pair w)
    (ops : List (Op A B)) (s g : State T) (valid : need m ops ≤ s.inputs.length)
    (enough : required f (pyGroups ops) ≤ s.inputs.length)
    (arity : g.outputs.length = (eval m ops s).outputs.length) :
    pairing pair g (eval m ops s) =
      pairing pair ((pyGroups ops).reverse.foldl (pullStep p) g) s +
        parameterPair p w g (pyGroups ops) := by
  rw [← sequential_correct hf ops s valid] at arity ⊢
  exact (reverse_chain h (pyGroups ops) s g enough arity).2.2

end Adjoint

section Metadata

structure Pipeline (A B T S : Type) where
  forward : Children A B T
  save : Group A B → T → List T → T → List T → S
  backward : S → Children A B T

def saveOne (p : Pipeline A B T S) (op : Group A B) (s y : State T) :=
  p.save op s.x (s.inputs.take (ports p.forward op)) y.x (y.outputs.drop s.outputs.length)

abbrev Tape (A B S : Type) := List (Group A B × S)

def tape (p : Pipeline A B T S) : List (Group A B) → State T → Tape A B S
  | [], _ => []
  | op :: gs, s =>
    let y := pyStep p.forward s op
    tape p gs y ++ [(op, saveOne p op s y)]

def gradients (p : Pipeline A B T S) (t : Tape A B S) (g : State T) :=
  t.foldl (fun u node => pullStep (p.backward node.2) u node.1) g

theorem tape_order (p : Pipeline A B T S) (gs : List (Group A B)) (s : State T) :
    (tape p gs s).map Prod.fst = gs.reverse := by
  induction gs generalizing s with
  | nil => rfl
  | cons g gs ih => simp [tape, ih]

structure Matches (p q : Children A B T) : Prop where
  count : ∀ os, p.arity os = q.arity os
  plain : ∀ b x, p.plain b x = q.plain b x
  fused : ∀ os x xs, xs.length ≤ p.arity os → p.fused os x xs = q.fused os x xs

structure ContractsMeta (p q : Pipeline A B T S) : Prop where
  forward : Matches p.forward q.forward
  save : ∀ op x xs y ys, p.save op x xs y ys = q.save op x xs y ys
  backward : ∀ saved, Matches (p.backward saved) (q.backward saved)

private theorem next_match {p q : Children A B T} (h : Matches p q)
    (s : State T) (op : Group A B) : pyStep p s op = pyStep q s op := by
  cases op with
  | inr b => simp [pyStep, h.plain]
  | inl os =>
    rw [fused_step, fused_step, h.fused _ _ _ (by rw [List.length_take]; omega), h.count]

private theorem pull_match {p q : Children A B T} (h : Matches p q)
    (s : State T) (op : Group A B) : pullStep p s op = pullStep q s op := by
  cases op with
  | inr b => simp [pullStep, h.plain]
  | inl os =>
    have bound : (s.outputs.drop (s.outputs.length - p.arity os)).length ≤ p.arity os := by
      rw [List.length_drop]; omega
    simp only [pullStep, h.fused _ _ _ bound]
    rw [h.count]

variable {p q : Pipeline A B T S}

private theorem history (h : ContractsMeta p q) (gs : List (Group A B)) (s : State T) :
    gs.foldl (pyStep p.forward) s = gs.foldl (pyStep q.forward) s ∧
    tape p gs s = tape q gs s := by
  induction gs generalizing s with
  | nil => exact ⟨rfl, rfl⟩
  | cons op gs ih =>
    have num : ports p.forward op = ports q.forward op := by
      cases op <;> simp [ports, h.forward.count]
    obtain ⟨a, b⟩ := ih (pyStep q.forward s op)
    simp only [List.foldl_cons, tape, next_match h.forward, saveOne, num, h.save, a, b, and_self]

theorem fake_real (h : ContractsMeta p q) (ops : List (Op A B)) (s g : State T) :
    let gs := pyGroups ops
    pyForward p.forward ops s = pyForward q.forward ops s ∧
      tape p gs s = tape q gs s ∧
      gradients p (tape p gs s) g = gradients q (tape q gs s) g := by
  obtain ⟨out, saved⟩ := history h (pyGroups ops) s
  refine ⟨out, saved, ?_⟩
  rw [saved]
  generalize tape q (pyGroups ops) s = t
  induction t generalizing g with
  | nil => rfl
  | cons hd t ih =>
    simp only [gradients, List.foldl_cons, pull_match (h.backward hd.2)]
    exact ih _

end Metadata

#print axioms fake_real
#print axioms tape_order
#print axioms reverse_chain
#print axioms sequential_adjoint

end TESequential
