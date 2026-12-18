-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedTail

namespace GroupedTail
open TEGrouped

theorem sizes_iff (native : Bool) (sizes : List Nat) (rows y g : Nat) (dx : Bool) :
    (sizes.sum ≤ rows ∧ y = forward native sizes rows ∧
        (dx → g = backward native sizes rows) ∧ (native = false → sizes.sum = rows)) ↔
      (if native then sizes.sum ≤ rows else sizes.sum = rows) ∧
        y = rows ∧ (dx → g = rows) := by
  cases native <;> simp [forward, backward] <;> grind

variable {e : Nat} {X Y W A : Type}

def logical (want : Bool) : Config :=
  ⟨false, false, want, true, false, false, true, false, false, false, true⟩

def replaceActive (values original : List A) := values ++ original.drop values.length

def PrefixWrite (actual reference original : List A) (n : Nat) : Prop :=
  actual.length = original.length ∧ actual.take n = reference ∧
    actual.drop n = original.drop n

private theorem update (values original : List A) (n : Nat)
    (len : values.length = n) (fits : n ≤ original.length) :
    PrefixWrite (replaceActive values original) values original n := by
  subst n
  unfold PrefixWrite replaceActive
  simp <;> omega

variable [Zero Y] [Add Y] [Zero W] [Add W] {k : Kernels X Y W} {r : Linear X Y W}
  (hk : Contract k r) (want : Bool) (p : Params e Y W)
  (x : Fin e → List X) (g : Fin e → List Y) (aligned : ∀ i, (x i).length = (g i).length)

include hk aligned in
theorem prefixes :
    let ref := reference r (logical want) p x g
    active k want (pack p x g) = (ref.y, ref.dx, ref.dw) := by
  have hx : ∀ i, cut (pack p x g) (pack p x g).x i = x i :=
    cut_cat (pack p x g) x (fun _ => rfl)
  have hg : ∀ i, cut (pack p x g) (pack p x g).g i = g i :=
    cut_cat (pack p x g) g aligned
  simp only [active, hx, hg, hk.fwd, hk.dx, fun i => hk.dw (x i) (g i) (aligned i)]
  cases want <;> rfl

include hk aligned in
theorem trailing_rows (out : List Y) (dgrad : List X)
    (room : (cat x).length ≤ out.length) (same : dgrad.length = out.length) :
    let live := (cat x).length
    let values := active k want (pack p x g)
    let ref := reference r (logical want) p x g
    PrefixWrite (replaceActive values.1 out) ref.y out live ∧
    (if want then PrefixWrite (replaceActive (values.2.1.getD []) dgrad)
      (ref.dx.getD []) dgrad live else values.2.1 = none) ∧
    values.2.2 = ref.dw := by
  dsimp only
  rw [prefixes hk want p x g aligned]
  refine ⟨update _ _ _ ?_ room, ?_, rfl⟩
  · simp [reference, cat, List.length_flatten, List.map_ofFn, Function.comp_def]
  · cases want
    · rfl
    · refine update _ _ _ ?_ (same.symm ▸ room)
      simp [reference, logical, cat, List.length_flatten, List.map_ofFn, Function.comp_def,
        ← aligned]

#print axioms sizes_iff
#print axioms prefixes
#print axioms trailing_rows
end GroupedTail
