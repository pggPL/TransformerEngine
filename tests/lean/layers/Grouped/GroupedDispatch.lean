-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedDispatch

namespace GroupedDispatch
open TEGrouped
variable {X Y W : Type}

def controls (c : Flags) : GroupedQuantized.Flags :=
  ⟨true, true, false, false, c.dx, c.dw, c.save, c.bias, c.high, c.dequant⟩

def project (r : GroupedQuantized.Result X Y W) : Products X Y W := ⟨r.y, r.dx, r.dw, r.db⟩

variable (q : Directions X Y W) (c : Flags) (a : GroupedQuantized.Args X Y W)

def weight := if c.high then a.w else if c.dequant then q.dequantw (q.w a.w) else q.wc a.w
def input := if c.high then a.x else if c.dequant then q.dequantx (q.x a.x) else q.xc a.x
def rowGrad := if c.high || c.dequant then a.g else q.g a.g
def colGrad := if c.high || c.dequant then a.g else q.gc a.g

def products (k : Kernels X Y W) : Products X Y W where
  y := k.fwd (q.w a.w) (q.x a.x) (if c.bias then some a.b else none)
  dx := if c.dx then some (k.dx (weight q c a) (rowGrad q c a)) else none
  dw := if c.dw then some (k.dw (input q c a) (colGrad q c a)) else none
  db := if c.bias then some (k.reduce a.g) else none

theorem dispatch (k : Kernels X Y W) : python k q c a = products q c a k := by
  simp only [python, products, weight, input, rowGrad, colGrad, Products.mk.injEq]
  (repeat' apply And.intro) <;> grind

theorem same_orientation (k : Kernels X Y W)
    (hx : q.xc a.x = q.x a.x) (hg : q.gc a.g = q.g a.g) (hw : q.wc a.w = q.w a.w) :
    python k q c a = project (GroupedQuantized.python k q.toQuantizers (controls c) a) := by
  rw [dispatch, GroupedQuantized.operands]
  simp [products, project, weight, input, rowGrad, colGrad, hx, hg, hw, controls,
    GroupedQuantized.slotPlan, GroupedQuantized.weight, GroupedQuantized.backwardInput,
    GroupedQuantized.backwardWeight, GroupedQuantized.dy, GroupedQuantized.reuse]
  exact ⟨rfl, rfl, rfl⟩

variable [Zero Y] [Add Y] [Zero W] [Add W]

theorem directional_products {k : Kernels X Y W} {r : Linear X Y W} (hk : Contract k r)
    (aligned : (input q c a).length = (colGrad q c a).length) :
    python k q c a =
      { y := (q.x a.x).map fun x =>
          if c.bias then r.mul (q.w a.w) x + a.b else r.mul (q.w a.w) x
        dx := if c.dx then some ((rowGrad q c a).map (r.adj (weight q c a))) else none
        dw := if c.dw then some ((colGrad q c a).zipWith r.outer (input q c a)).sum else none
        db := if c.bias then some a.g.sum else none } := by
  rw [dispatch]
  simp only [products, hk.fwd, hk.dx, hk.dw _ _ aligned, hk.reduce]
  cases c.bias <;> rfl

theorem plain_refines {e : Nat} {k : Kernels X Y W} {r : Linear X Y W} (hk : Contract k r)
    (cfg : Config) (p : Params e Y W) (x : Fin e → List X) (g : Fin e → List Y)
    (aligned : ∀ i, (x i).length = (g i).length) :
    plain k cfg (pack p x g) = reference r cfg p x g := by
  change TEGrouped.python k cfg (pack p x g) = _
  exact grouped_correct hk cfg p x g aligned

#print axioms plain_refines
#print axioms dispatch
#print axioms same_orientation
#print axioms directional_products
end GroupedDispatch
