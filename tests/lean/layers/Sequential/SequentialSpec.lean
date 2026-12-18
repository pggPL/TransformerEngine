-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace TESequential

abbrev Op (A B : Type) := Sum A B
abbrev Group (A B : Type) := Sum (List A) B

structure State (T : Type) where
  x : T
  inputs : List T
  outputs : List T

structure Children (A B T : Type) where
  plain : B → T → T
  arity : List A → Nat
  fused : List A → T → List T → T × List T

structure Model (A B T : Type) where
  plain : B → T → T
  arity : A → Nat
  basic : A → T → List T → T × List T

variable {A B T : Type}

def expand : Group A B → List (Op A B)
  | .inl ops => ops.map Sum.inl
  | .inr b => [.inr b]

def packed : List (Group A B) → Prop
  | [] => True
  | .inr _ :: gs => packed gs
  | .inl ops :: gs => ops ≠ [] ∧ (∀ os rest, gs ≠ .inl os :: rest) ∧ packed gs

def advance (m : Model A B T) (s : State T) : Op A B → State T
  | .inr b => {s with x := m.plain b s.x}
  | .inl a =>
    let r := m.basic a s.x (s.inputs.take (m.arity a))
    ⟨r.1, s.inputs.drop (m.arity a), s.outputs ++ r.2⟩

def need (m : Model A B T) (ops : List (Op A B)) : Nat :=
  (ops.map (Sum.elim m.arity (fun _ => 0))).sum

def eval (m : Model A B T) (ops : List (Op A B)) (s : State T) :=
  ops.foldl (advance m) s

structure Contracts (p : Children A B T) (m : Model A B T) : Prop where
  plain : ∀ b x, p.plain b x = m.plain b x
  arity : ∀ ops, ops ≠ [] → p.arity ops = need m (expand (.inl ops))
  fused : ∀ ops x xs, ops ≠ [] → xs.length = p.arity ops →
    let r := eval m (expand (.inl ops)) ⟨x, xs, []⟩
    p.fused ops x xs = (r.x, r.outputs)

end TESequential
