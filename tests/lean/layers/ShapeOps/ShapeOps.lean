-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedShapeOps

namespace ShapeOps

variable {n : ℕ}

def plus (x y : Tensor n) : Tensor n := ⟨x.shape, x.data + y.data⟩

structure Contracts (o : Native n) : Prop where
  reshape : ∀ x shape, o.reshape x shape = ⟨shape, x.data⟩
  add : ∀ x y, x.shape = y.shape → o.add x y = plus x y
  addInto : ∀ x y, x.shape = y.shape → o.addInto x y = plus x y

structure Valid (op : Op) (a : Inputs n) : Prop where
  extra : a.e.shape = a.x.shape
  grad : a.g.shape = if op = .reshape then a.target else a.x.shape
  extraGrad : a.h.shape = a.g.shape

def reference (op : Op) (c : Config) (a : Inputs n) : Step n :=
  let y := if op = .reshape then ⟨a.target, a.x.data⟩
    else if op = .add then plus a.x a.e else a.x
  let dx := if op = .reshape then ⟨a.x.shape, a.g.data⟩
    else if op == .fork && c.consumed then plus a.g a.h else a.g
  let writeExtra := op == .add && c.inPlace
  let writeGrad := op == .fork && c.inPlace && c.grad && c.consumed
  { output := y
    extra := if op = .fork then some a.x else none
    dx := if c.grad then some dx else none
    de := if c.grad && op == .add then some a.g else none
    saved := if c.grad && op == .reshape then some a.x.shape else none
    extraAfter := if writeExtra then y else a.e
    gradAfter := if writeGrad then dx else a.h
    aliasesExtra := writeExtra
    aliasesGrad := writeGrad }

variable {o : Native n} {op : Op} {a : Inputs n}

private theorem plus_comm (x y : Tensor n) (h : x.shape = y.shape) : plus x y = plus y x := by
  simp [plus, h, add_comm]

theorem step_correct (ho : Contracts o) (ha : Valid op a) (c : Config) :
    extracted o c a op = reference op c a := by
  have he := ha.extra
  have hh := ha.extraGrad
  cases op <;> cases hx : c.grad <;> cases hi : c.inPlace <;> cases hu : c.consumed <;>
    simp [extracted, reference, hx, hi, hu, ho.reshape, ho.add _ _ he, ho.add _ _ hh,
      ho.addInto _ _ he, ho.addInto _ _ hh, plus_comm _ _ he, plus_comm _ _ hh]

def pair (g x : Values n) : ℝ := ∑ i, g i * x i

def data : Option (Tensor n) → Values n
  | none => 0
  | some x => x.data

def loss (a : Inputs n) (c : Config) (s : Step n) : ℝ :=
  pair a.g.data s.output.data + if c.consumed then pair a.h.data (data s.extra) else 0

def pairing (s : Step n) (u v : Values n) : ℝ :=
  pair (data s.dx) u + pair (data s.de) v

def line (x u : Values n) (t : ℝ) : Values n := fun i => x i + t * u i

def perturb (a : Inputs n) (u v : Values n) (t : ℝ) : Inputs n :=
  { a with x := ⟨a.x.shape, line a.x.data u t⟩, e := ⟨a.e.shape, line a.e.data v t⟩ }

private theorem along (g x u : Values n) :
    HasDerivAt (fun t => pair g (line x u t)) (pair g u) 0 := by
  refine HasDerivAt.fun_sum fun i _ => HasDerivAt.const_mul _ ?_
  simpa [line] using (((hasDerivAt_id' (0 : ℝ)).mul_const (u i)).const_add (x i))

private theorem left_add (g h x : Values n) :
    pair (g + h) x = pair g x + pair h x := by
  simp [pair, add_mul, Finset.sum_add_distrib]

private theorem right_add (g x y : Values n) :
    pair g (x + y) = pair g x + pair g y := by
  simp [pair, mul_add, Finset.sum_add_distrib]

private theorem left_zero (x : Values n) : pair 0 x = 0 := by simp [pair]
private theorem right_zero (g : Values n) : pair g 0 = 0 := by simp [pair]

theorem backward_derivative (ho : Contracts o) (ha : Valid op a) (c : Config) (grad : c.grad)
    (u v : Values n) :
    HasDerivAt (fun t => loss a c (extracted o c (perturb a u v t) op))
      (pairing (extracted o c a op) u v) 0 := by
  have perturbed (t : ℝ) : Valid op (perturb a u v t) :=
    ⟨ha.extra, ha.grad, ha.extraGrad⟩
  simp only [step_correct ho ha, step_correct ho (perturbed _)]
  have main := along a.g.data a.x.data u
  cases op <;> cases used : c.consumed <;>
    simp [reference, pairing, loss, grad, used, data, perturb, plus, left_add, right_add,
      left_zero, right_zero]
  all_goals first
    | exact main
    | exact main.fun_add (along a.g.data a.e.data v)
    | exact main.fun_add (along a.h.data a.x.data u)

#print axioms step_correct
#print axioms backward_derivative

end ShapeOps
