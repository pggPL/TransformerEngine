-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOps

namespace GroupedOps

structure Linear (X Y W S : Type) where
  apply : W → X → Y
  adj : W → Y → X
  outer : Y → X → W
  scale : Y → S → Y
  dot : Y → Y → S

variable {X Y W S : Type} [Add Y] [Zero Y] [Add W] [Zero W]

def affine (r : Linear X Y W S) (w : W) (x : List X) (b : Option Y)
    (sc : Option (List S)) : List Y :=
  let raw := x.map (r.apply w)
  match b, sc with
  | none, _ => raw
  | some bias, none => raw.map (· + bias)
  | some bias, some scales => raw.zipWith (fun y s => y + r.scale bias s) scales

structure Contract (k : Kernels X Y W S) (r : Linear X Y W S) : Prop where
  tn : ∀ w x b s, k.tn w x b s = affine r w x b s
  nn : ∀ w g, k.nn w g = g.map (r.adj w)
  nt : ∀ x g, k.nt x g = (g.zipWith r.outer x).sum
  db : ∀ g, k.db g none = g.sum
  scaled : ∀ g s, k.db g (some s) = (g.zipWith r.scale s).sum
  ds : ∀ g b, k.ds g b = g.map (r.dot b)
  mul : k.mul = r.scale

def reference (r : Linear X Y W S) (c : Config) (p : Params X Y W S) : Result X Y W S :=
  let scaled := c.bias && c.scaled
  let dw := (p.g.zipWith r.outer p.x).sum
  { y := affine r p.w p.x (if c.bias then some p.b else none)
          (if scaled then some p.scales else none)
    dx := p.g.map (r.adj p.w)
    dw := if c.dw && !c.fuse then some dw else none
    db := if c.bias && c.db then
            some (if scaled then (p.g.zipWith r.scale p.scales).sum else p.g.sum)
          else none
    ds := if scaled then some (p.g.map (r.dot p.b)) else none
    main := if c.dw && c.fuse then (if c.overwrite then dw else p.main + dw) else p.main }

theorem batched_correct {k : Kernels X Y W S} {r : Linear X Y W S} (hk : Contract k r)
    (c : Config) (p : Params X Y W S) :
    batched k c p = reference r { c with scaled := false } p := by
  simp only [batched, reference, hk.tn, hk.nn, hk.nt, hk.db, Result.mk.injEq]
  refine ⟨?_, trivial, ?_, ?_, ?_, ?_⟩
  · cases c.bias <;> rfl
  · cases c.dw <;> cases c.fuse <;> rfl
  · cases c.bias <;> cases c.db <;> rfl
  · cases c.bias <;> rfl
  · cases c.dw <;> cases c.fuse <;> cases c.overwrite <;> rfl

omit [Zero Y] in
private theorem scale_add (f : S → Y) (ys : List Y) (ss : List S) :
    List.zipWith (· + ·) ys (ss.map f) = ys.zipWith (fun y s => y + f s) ss := by
  induction ys generalizing ss with
  | nil => rfl
  | cons y ys ih => cases ss <;> simp [ih]

theorem grouped_correct {k : Kernels X Y W S} {r : Linear X Y W S} (hk : Contract k r)
    (c : Config) (p : Params X Y W S) :
    grouped k c p = reference r { c with db := true } p := by
  simp only [grouped, reference, hk.tn, hk.nn, hk.nt, hk.db, hk.scaled, hk.ds, hk.mul,
    scale_add, Result.mk.injEq]
  refine ⟨?_, trivial, ?_, ?_, ?_, ?_⟩
  · cases c.bias <;> cases c.scaled <;> cases c.graph <;> rfl
  · cases c.dw <;> cases c.fuse <;> rfl
  · cases c.bias <;> cases c.scaled <;> rfl
  · cases c.bias <;> cases c.scaled <;> rfl
  · cases c.dw <;> cases c.fuse <;> cases c.overwrite <;> rfl

theorem grouped_paths_agree {k : Kernels X Y W S} {r : Linear X Y W S} (hk : Contract k r)
    (c : Config) (p : Params X Y W S) :
    grouped k { c with graph := true } p = grouped k { c with graph := false } p := by
  rw [grouped_correct hk, grouped_correct hk]
  rfl

theorem grouped_batched_agree {kg kb : Kernels X Y W S} {r : Linear X Y W S}
    (hg : Contract kg r) (hb : Contract kb r) (c : Config) (p : Params X Y W S) :
    grouped kg { c with scaled := false } p = batched kb { c with db := true } p := by
  rw [grouped_correct hg, batched_correct hb]

#print axioms batched_correct
#print axioms grouped_correct
#print axioms grouped_paths_agree
#print axioms grouped_batched_agree

end GroupedOps
