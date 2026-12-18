-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsQuantized
import Mathlib.Algebra.Group.Basic

namespace GroupedOps.Quantized

variable {X Y W S : Type}

def effectiveX (q : Ops X Y W) (mx save : Bool) :=
  if save then (if mx then q.replayColumn else q.replayRow)
  else if mx then q.xColumn else q.xRow

def product [Add W] [Zero W] (r : Linear X Y W S) (q : Ops X Y W) (mx save : Bool)
    (p : Params X Y W S) :=
  let g := if mx then q.dyColumn p.g else q.dyRow p.g
  (g.zipWith r.outer (effectiveX q mx save p.x)).sum

variable [Add Y] [Zero Y] [AddLeftCancelMonoid W]
  {k : Kernels X Y W S} {r : Linear X Y W S}

def expected (r : Linear X Y W S) (q : Ops X Y W) (mx save : Bool)
    (c : Config) (p : Params X Y W S) : Result X Y W S :=
  let dw := product r q mx save p
  let w := if mx then q.wColumn p.w else q.wRow p.w
  { y := affine r (q.wRow p.w) (q.xRow p.x) (if c.bias then some p.b else none) none
    dx := (q.dyRow p.g).map (r.adj w)
    dw := if c.dw && !c.fuse then some dw else none
    db := if c.bias && c.db then some p.g.sum else none
    ds := none
    main := if c.dw && c.fuse then (if c.overwrite then dw else p.main + dw) else p.main }

theorem quantized_correct (hk : Contract k r) (q : Ops X Y W) (mx save : Bool)
    (c : Config) (p : Params X Y W S) :
    extracted k q mx save c p = expected r q mx save c p := by
  cases mx <;> cases save <;>
    simp [extracted, expected, product, effectiveX, hk.tn, hk.nn, hk.nt, hk.db, Result.mk.injEq] <;>
    cases c.bias <;> cases c.dw <;> cases c.fuse <;> simp [affine]

theorem replay_iff (hk : Contract k r) (q : Ops X Y W) (mx : Bool)
    (c : Config) (p : Params X Y W S) :
    extracted k q mx true c p = extracted k q mx false c p ↔
      c.dw = false ∨ product r q mx true p = product r q mx false p := by
  rw [quantized_correct hk, quantized_correct hk]
  cases h : c.dw <;> cases f : c.fuse <;> cases o : c.overwrite <;>
    simp [expected, h, f, o, Result.mk.injEq]

theorem replay_exact (hk : Contract k r) (q : Ops X Y W) (mx : Bool)
    (c : Config) (p : Params X Y W S)
    (eq : effectiveX q mx true p.x = effectiveX q mx false p.x) :
    extracted k q mx true c p = extracted k q mx false c p := by
  apply (replay_iff hk _ _ _ _).mpr
  exact Or.inr (by simp only [product, eq])

#print axioms quantized_correct
#print axioms replay_iff
#print axioms replay_exact
end GroupedOps.Quantized
