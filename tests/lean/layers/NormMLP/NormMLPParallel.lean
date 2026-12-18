-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPCorrectness

namespace NormMLP.Parallel
open NormMeta Joint TELinear

def specification (c : Profile) (d : Dims) : Route :=
  let expand (v : Expr) := if c.sp then Expr.gather v else v
  let sum (v : Expr) := if c.sp then Expr.scatter v else Expr.reduce v
  let total := c.sp && c.gathered
  let y := sum .projected
  let adj := if c.aux && total then Expr.plus .partialGrad .residual else .partialGrad
  { fc₁ := expand .norm
    out := if c.bias = .applied then .plus y .bias else y
    norm := if c.aux then some (if total then .gather .norm else .norm) else none
    fc₂Back := expand .grad
    normBack := if c.aux && !total then .plus (sum adj) .residual else sum adj
    rows := d.m
    w₁ := if c.dw₁ then some (expand .norm) else none
    w₂ := if c.dw₂ then some (expand .grad) else none }

theorem communication (c : Profile) (d : Dims) (hr : 0 < d.r) :
    routed c d = specification c d := by
  cases s : c.sp <;> cases a : c.aux <;> cases g : c.gathered <;> cases b : c.bias <;>
    simp [routed, specification, s, a, g, b, Nat.mul_div_cancel _ hr]

theorem metadata (c : Profile) (d : Dims) (hr : 0 < d.r) :
    agree (real c d) (fake c d) := by
  simp only [agree, real, fake, Nat.mul_div_cancel _ hr, ite_self]

#print axioms communication
#print axioms metadata


theorem visible (c : Profile) (d : Dims) (hr : 0 < d.r) :
    let localInput := plain (dense [d.m, d.k]) "bf16" "gpu"
    let total := plain (dense [d.m * d.r, d.k]) "bf16" "gpu"
    let aux := if c.aux then (if c.sp && c.gathered then total else localInput) else none
    (real c d).take 2 = [localInput, aux] ∧ (real c d)[18]? = some localInput := by
  rw [show real c d = fake c d from metadata c d hr]
  cases hs : c.sp <;> cases ha : c.aux <;> cases hg : c.gathered <;>
    simp [fake, hs, ha, hg]

#print axioms visible

abbrev Rank (d : Dims) := Fin d.r
abbrev V (d : Dims) := Vec (d.m * d.k)

structure Local (d : Dims) where
  input : Rank d → V d
  norm : Rank d → V d
  projected : Rank d → Rank d → V d
  bias : Rank d → V d
  grad : Rank d → V d
  partialGrad : Rank d → Rank d → V d
  residual : Rank d → Rank d → V d
  dx : Rank d → V d → V d
  normParams : Rank d → V d → ℝ
  mlpParams : Rank d → Rank d → ℝ

variable {d : Dims}

def eval (p : Local d) : Expr → Rank d → Rank d → V d
  | .norm, _, i => p.norm i
  | .projected, r, i => p.projected r i
  | .grad, _, i => p.grad i
  | .partialGrad, r, i => p.partialGrad r i
  | .bias, _, i => p.bias i
  | .residual, r, i => p.residual r i
  | .plus x y, r, i => eval p x r i + eval p y r i
  | .gather x, _, i => eval p x i i
  | .reduce x, _, i => ∑ r, eval p x r i
  | .scatter x, _, i => ∑ r, eval p x r i

def extras (c : Profile) (p : Local d) (i : Rank d) : V d :=
  if c.aux then (if c.sp && c.gathered then ∑ r, p.residual r i else p.residual i i)
  else 0

def auxPair (c : Profile) (p : Local d) (i : Rank d) :=
  match (routed c d).norm with
  | some x => if c.sp && c.gathered then ∑ r, inner (p.residual r i) (eval p x r i)
              else inner (p.residual i i) (eval p x i i)
  | none => 0

theorem norm_input (c : Profile) (hr : 0 < d.r) (p : Local d) (i : Rank d) :
    eval p (routed c d).normBack i i = (∑ r, p.partialGrad r i) + extras c p i := by
  rw [communication c d hr]
  cases hs : c.sp <;> cases ha : c.aux <;> cases hg : c.gathered <;>
    simp [specification, eval, extras, hs, ha, hg, Finset.sum_add_distrib]

private theorem leftSum (v : Rank d → V d) (w : V d) :
    inner (∑ r, v r) w = ∑ r, inner (v r) w := by
  simp only [inner, Finset.sum_apply, Finset.sum_mul]
  rw [Finset.sum_comm]

private theorem rightSum (v : Rank d → V d) (w : V d) :
    inner w (∑ r, v r) = ∑ r, inner w (v r) := by
  simp only [inner, Finset.sum_apply, Finset.mul_sum]
  rw [Finset.sum_comm]

private theorem leftAdd {n : ℕ} (a b w : Vec n) :
    inner (a + b) w = inner a w + inner b w := by
  simp [inner, add_mul, Finset.sum_add_distrib]

private theorem rightAdd {n : ℕ} (a b w : Vec n) :
    inner w (a + b) = inner w a + inner w b := by
  simp [inner, mul_add, Finset.sum_add_distrib]

theorem auxiliary (c : Profile) (hr : 0 < d.r) (p : Local d) (i : Rank d) :
    auxPair c p i = inner (extras c p i) (p.norm i) := by
  unfold auxPair
  rw [communication c d hr]
  cases hs : c.sp <;> cases ha : c.aux <;> cases hg : c.gathered <;>
    simp [specification, eval, extras, hs, ha, hg, leftSum] <;> simp [inner]

theorem projection (c : Profile) (hr : 0 < d.r) (p : Local d) (i : Rank d) :
    inner (p.grad i) (eval p (routed c d).out i i) =
      (∑ r, inner (p.grad i) (p.projected r i)) +
        if c.bias = .applied then inner (p.grad i) (p.bias i) else 0 := by
  rw [communication c d hr]
  cases hs : c.sp <;> cases hb : c.bias <;>
    simp [specification, eval, hs, hb, rightAdd, rightSum]

theorem adjoint (c : Profile) (hr : 0 < d.r) (p : Local d) (i : Rank d)
    (normLaw : ∀ g, inner g (p.norm i) = inner (p.dx i g) (p.input i) + p.normParams i g)
    (mlpLaw : ∀ r, inner (eval p (routed c d).fc₂Back r i) (p.projected r i) =
      inner (p.partialGrad r i) (eval p (routed c d).fc₁ r i) + p.mlpParams r i) :
    let g := eval p (routed c d).normBack i i
    inner (p.grad i) (eval p (routed c d).out i i) + auxPair c p i =
      inner (p.dx i g) (p.input i) + p.normParams i g + (∑ r, p.mlpParams r i) +
        if c.bias = .applied then inner (p.grad i) (p.bias i) else 0 := by
  have law (r : Rank d) : inner (p.grad i) (p.projected r i) =
      inner (p.partialGrad r i) (p.norm i) + p.mlpParams r i := by
    have h := mlpLaw r
    rw [communication c d hr] at h
    cases hs : c.sp <;> simpa [specification, eval, hs] using h
  dsimp only
  rw [← normLaw, norm_input c hr, auxiliary c hr, projection c hr, leftAdd, leftSum]
  simp only [law, Finset.sum_add_distrib]
  ring

#print axioms norm_input
#print axioms auxiliary
#print axioms projection
#print axioms adjoint

end NormMLP.Parallel
