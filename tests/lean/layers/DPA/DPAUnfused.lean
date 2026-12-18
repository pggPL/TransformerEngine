-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPAUnfused

namespace Unfused

def extracted (c : Flags) : Expr :=
  output c (mix c (probs c (logits c (score c))))

theorem order (c : Flags) : extracted c = attention c := by
  have raw : score c = inner c := by
    cases t : c.thd <;> cases g : c.grouped <;> simp [t, g, score, inner, memory]
  have pre (x : Expr) : logits c x = transform c x := by
    cases a : c.scaled <;> cases b : c.pre <;> cases d : c.post <;>
      cases e : c.cap <;> cases f : c.sink <;> simp [logits, transform, a, b, d, e, f]
  have post (x : Expr) : mix c x = outer c x := by
    cases t : c.thd <;> cases g : c.grouped <;> cases s : c.sink <;>
      simp [t, g, s, mix, outer, memory]
  simp only [extracted, pre, raw, post, attention, probs, output]
  cases a : c.scaled <;> simp

structure Ops (T : Type) where
  unary : Unary → T → T
  binary : Binary → T → T → T
  push : Unary → T → T → T
  push₂ : Binary → T → T → T → T → T
  pull : Unary → T → T → T
  pull₂ : Binary → T → T → T → T × T

variable {T R : Type} (o : Ops T) (x v : Port → T)

def value : Expr → T
  | .input p => x p
  | .unary u a => o.unary u (value a)
  | .binary b a d => o.binary b (value a) (value d)

def jvp : Expr → T
  | .input p => v p
  | .unary u a => o.push u (value o x a) (jvp a)
  | .binary b a d => o.push₂ b (value o x a) (value o x d) (jvp a) (jvp d)

def gradients : Expr → T → List (Port × T)
  | .input p, g => [(p,g)]
  | .unary u a, g => gradients a (o.pull u (value o x a) g)
  | .binary b a d, g =>
    let z := o.pull₂ b (value o x a) (value o x d) g
    gradients a z.1 ++ gradients d z.2

def ports : Expr → List Port
  | .input p => [p]
  | .unary _ a => ports a
  | .binary _ a d => ports a ++ ports d

private theorem gradient_ports (a : Expr) (g : T) :
    (gradients o x a g).map Prod.fst = ports a := by
  induction a generalizing g with
  | input => rfl
  | unary _ _ h => exact h _
  | binary _ _ _ l r => simp only [gradients, List.map_append, l, r, ports]

theorem requested (c : Flags) (g : T) :
    (gradients o x (extracted c) g).map Prod.fst =
      [.q, .k] ++ (if c.pre || c.post then [.bias] else []) ++
        (if c.sink then [.offset] else []) ++ [.v] := by
  have discard (b : Bool) (x y : Expr) : ports (if b then x else y) =
      if b then ports x else ports y := by split <;> rfl
  simp only [gradient_ports, order, attention, outer, transform, inner, memory, discard, ports,
    ite_self]
  cases a : c.pre <;> cases b : c.post <;> cases d : c.sink <;> simp

variable [AddMonoid R] (pair : T → T → R)

structure Contracts : Prop where
  unary : ∀ u a da g, pair (o.pull u a g) da = pair g (o.push u a da)
  binary : ∀ b a d da dd g,
    let z := o.pull₂ b a d g
    pair z.1 da + pair z.2 dd = pair g (o.push₂ b a d da dd)

def pairing : List (Port × T) → R
  | [] => 0
  | (key, g) :: gs => pair g (v key) + pairing gs

private theorem decompose (a b : List (Port × T)) :
    pairing v pair (a ++ b) = pairing v pair a + pairing v pair b := by
  induction a with
  | nil => simp [pairing]
  | cons _ _ ih => simp [pairing, ih, add_assoc]

variable {o pair}

private theorem adjoint (h : Contracts o pair) (a : Expr) (g : T) :
    pairing v pair (gradients o x a g) = pair g (jvp o x v a) := by
  induction a generalizing g with
  | input => simp [pairing, gradients, jvp]
  | unary _ _ ih => rw [gradients, jvp, ih, h.unary]
  | binary _ _ _ l r =>
    rw [gradients, decompose, l, r, jvp, h.binary]

theorem forward_backward (h : Contracts o pair) (c : Flags) (g : T) :
    value o x (extracted c) = value o x (attention c) ∧
      pairing v pair (gradients o x (extracted c) g) = pair g (jvp o x v (attention c)) := by
  rw [order]
  exact ⟨rfl, adjoint x v h _ g⟩

#print axioms order
#print axioms requested
#print axioms forward_backward

end Unfused
