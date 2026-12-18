-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGrouped

namespace TEGrouped

variable {X Y W A : Type}

structure Linear (X Y W : Type) where
  mul : W → X → Y
  adj : W → Y → X
  outer : Y → X → W

def cat (xs : Fin 3 → List A) := xs 0 ++ xs 1 ++ xs 2

def pack (p : Params Y W) (x : Fin 3 → List X) (g : Fin 3 → List Y) : Packed X Y W :=
  ⟨p, cat x, cat g, fun i => (x i).length⟩

theorem cut_cat (p : Packed X Y W) (xs : Fin 3 → List A)
    (h : ∀ i, p.sizes i = (xs i).length) (i : Fin 3) :
    cut p (cat xs) i = xs i := by
  have hi : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases hi with rfl | rfl | rfl <;> simp [cut, cat, h, List.append_assoc, ← List.drop_drop]

variable [Add Y] [Zero Y] [Add W] [Zero W]

structure Contract (k : Kernels X Y W) (r : Linear X Y W) : Prop where
  fwd : ∀ w x b, k.fwd w x b = x.map fun a =>
    match b with
    | none => r.mul w a
    | some y => r.mul w a + y
  dx : ∀ w g, k.dx w g = g.map (r.adj w)
  dw : ∀ x g, x.length = g.length → k.dw x g = (g.zipWith r.outer x).sum
  db : ∀ g, k.db g = g.sum
  reduce : ∀ g, k.reduce g = g.sum
  groupedDb : ∀ g, k.groupedDb g = g.sum

def reference (r : Linear X Y W) (c : Config) (p : Params Y W)
    (x : Fin 3 → List X) (g : Fin 3 → List Y) : Result X Y W :=
  let ids : List (Fin 3) := [0, 1, 2]
  let dw i := ((g i).zipWith r.outer (x i)).sum
  let applyBias := c.bias && !c.ret
  { y := cat fun i => (x i).map fun a =>
      if applyBias then r.mul (p.weight i) a + p.bias i else r.mul (p.weight i) a
    returned := if c.ret then some (ids.map fun i => if c.bias then some (p.bias i) else none)
                else none
    dx := if c.dx then some (cat fun i => (g i).map (r.adj (p.weight i))) else none
    dw := ids.map fun i => if c.dw && !c.fuse && !c.delay then some (dw i) else none
    db := if c.bias then ids.map fun i => if c.ret then none else some (g i).sum else []
    queued := if c.dw && c.delay then 1 else 0
    main := ids.map fun i =>
      if c.dw && c.fuse then
        if c.first || c.overwrite then dw i else p.main i + dw i
      else p.main i
    grad := ids.map fun i =>
      if c.dw && !c.fuse && c.delay then
        some (if c.prior then p.old i + dw i else dw i)
      else if c.prior then some (p.old i) else none }

theorem grouped_correct {k : Kernels X Y W} {r : Linear X Y W} (hk : Contract k r)
    (c : Config) (p : Params Y W) (x : Fin 3 → List X) (g : Fin 3 → List Y)
    (aligned : ∀ i, (x i).length = (g i).length) :
    python k c (pack p x g) = reference r c p x g := by
  have hx := cut_cat (pack p x g) x (fun _ => rfl)
  have hg := cut_cat (pack p x g) g aligned
  change ∀ i, cut (pack p x g) (pack p x g).x i = x i at hx
  change ∀ i, cut (pack p x g) (pack p x g).g i = g i at hg
  have hw := fun i => hk.dw (x i) (g i) (aligned i)
  simp only [python, reference, hx, hg, hk.fwd, hk.dx, hw, hk.db, hk.reduce,
    hk.groupedDb, Result.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · cases c.bias <;> cases c.ret <;> simp [pack, cat]
  · cases c.bias <;> cases c.ret <;> rfl
  · rfl
  · cases c.dw <;> cases c.fuse <;> cases c.delay <;> rfl
  · cases c.bias <;> cases c.ret <;> simp
  · cases c.dw <;> rfl
  · cases c.dw <;> cases c.fuse <;> cases c.first <;>
      cases c.overwrite <;> rfl
  · cases c.dw <;> cases c.fuse <;> cases c.delay <;>
      cases c.prior <;> rfl

def accumulate {T : Type} [Add T] : Option T → Option T → Option T
  | some a, some b => some (a + b)
  | a, none => a
  | none, b => b

def delivered (fuse : Bool) (res : Result X Y W) :=
  if fuse then res.main.map some else res.grad.zipWith accumulate res.dw

theorem weight_delivery {k : Kernels X Y W} {r : Linear X Y W} (hk : Contract k r)
    (c : Config) (p : Params Y W) (x : Fin 3 → List X) (g : Fin 3 → List Y)
    (aligned : ∀ i, (x i).length = (g i).length) :
    delivered c.fuse (python k c (pack p x g)) =
      ([0, 1, 2] : List (Fin 3)).map fun i =>
        let previous := if c.fuse then some (p.main i) else if c.prior then some (p.old i) else none
        let dw := ((g i).zipWith r.outer (x i)).sum
        if c.dw then
          if c.fuse && (c.first || c.overwrite) then some dw else accumulate previous (some dw)
        else previous := by
  rw [grouped_correct hk c p x g aligned]
  dsimp only [delivered, reference]
  cases c.fuse <;> cases c.dw <;> cases c.delay <;> cases c.prior <;>
    simp [accumulate, apply_ite some]

def biasDelivery (res : Result X Y W) (h : Fin 3 → Y) :=
  let extra := (res.returned.getD [none, none, none]).zipWith
    (fun b dy => b.map fun _ => dy) [h 0, h 1, h 2]
  res.db.zipWith accumulate extra

theorem bias_delivery {k : Kernels X Y W} {r : Linear X Y W} (hk : Contract k r)
    (c : Config) (p : Params Y W) (x : Fin 3 → List X) (g : Fin 3 → List Y)
    (aligned : ∀ i, (x i).length = (g i).length) (h : Fin 3 → Y) :
    biasDelivery (python k c (pack p x g)) h =
      if c.bias then ([0, 1, 2] : List (Fin 3)).map fun i =>
        some (if c.ret then h i else (g i).sum)
      else [] := by
  rw [grouped_correct hk c p x g aligned]
  dsimp only [biasDelivery, reference]
  cases c.bias <;> cases c.ret <;> rfl

#print axioms cut_cat
#print axioms grouped_correct
#print axioms weight_delivery
#print axioms bias_delivery

end TEGrouped
