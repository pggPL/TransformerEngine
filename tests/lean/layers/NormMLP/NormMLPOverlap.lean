-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPOverlap

namespace NormMLP.Overlap
open Parallel NormMeta

variable {d : Dims}

def ordinary (c : Request) : Profile :=
  ⟨true, c.aux, c.gathered, false, false, c.dw1, c.dw2, .off⟩

def dropped (c : Request) : Bool :=
  c.aux && c.gathered && (c.rsD || (if c.mp then c.bulkD else c.bulkW && c.dw1))

def policy (c : Request) : Launch :=
  let ag := c.ag && !c.gathered
  let check := ag && c.mp && c.dw2
  let bulk := !c.mp && !c.rsD && c.dw1
  { f1 := ag
    f2 := c.rs
    d2 := ag
    reuse := check && c.keep
    retry := check && !c.keep
    d1 := c.rsD || (c.mp && c.bulkD)
    bulkD := bulk && c.bulkD
    bulkW := bulk && c.bulkW }

theorem communication_mode (c : Request) : launched c = policy c := by
  simp [launched, policy]
  grind

theorem drop_iff (c : Request) : dropped c ↔
    c.aux ∧ c.gathered ∧ ((launched c).d1 ∨ (launched c).bulkW) := by
  simp [communication_mode, dropped, policy]
  grind

theorem routes (c : Request) (hr : 0 < d.r) :
    let usual := routed (ordinary c) d
    actual c d = if dropped c then {usual with normBack := .scatter .partialGrad}
                else usual := by
  dsimp only
  rw [communication _ _ hr]
  simp [actual, dropped, specification, ordinary, Nat.mul_div_cancel _ hr]
  grind

theorem metadata (c : Request) (hr : 0 < d.r) :
    agree (real c d) (fake c d) := by
  simp [agree, real, fake, Nat.mul_div_cancel _ hr]

theorem matches_iff (c : Request) (hr : 0 < d.r) :
    actual c d = routed (ordinary c) d ↔ dropped c = false := by
  rw [routes c hr, communication _ _ hr]
  cases a : dropped c
  · simp
  · obtain ⟨⟨b, g⟩, _⟩ := show (c.aux = true ∧ c.gathered = true) ∧ _ from
      (by simpa only [dropped, Bool.and_eq_true] using a)
    simp [specification, ordinary, b, g]

theorem norm_input_iff (c : Request) (hr : 0 < d.r) (p : Local d) (i : Rank d) :
    eval p (actual c d).normBack i i = (∑ r, p.partialGrad r i) + extras (ordinary c) p i ↔
      dropped c = false ∨ extras (ordinary c) p i = 0 := by
  rw [routes c hr]
  cases a : dropped c <;> simp [eval, norm_input _ hr, eq_comm]

def paired (c : Request) (p : Local d) (i : Rank d) : Prop :=
  let g := eval p (actual c d).normBack i i
  inner (p.grad i) (eval p (actual c d).out i i) + auxPair (ordinary c) p i =
    inner (p.dx i g) (p.input i) + p.normParams i g + ∑ r, p.mlpParams r i

theorem adjoint_iff (c : Request) (hr : 0 < d.r) (p : Local d) (i : Rank d)
    (normLaw : ∀ g, inner g (p.norm i) = inner (p.dx i g) (p.input i) + p.normParams i g)
    (mlpLaw : ∀ r, inner (p.grad i) (p.projected r i) =
      inner (p.partialGrad r i) (p.norm i) + p.mlpParams r i) :
    paired c p i ↔ dropped c = false ∨ auxPair (ordinary c) p i = 0 := by
  have law := adjoint (ordinary c) hr p i normLaw (by
    intro r
    rw [communication _ _ hr]
    exact mlpLaw r)
  have miss := adjoint (ordinary {c with aux := false}) hr p i normLaw (by
    intro r
    rw [communication _ _ hr]
    exact mlpLaw r)
  rw [auxiliary _ hr, communication _ _ hr] at miss
  rw [communication _ _ hr] at law
  simp [specification, ordinary, extras, inner] at miss
  simp [specification, ordinary] at law
  unfold paired
  rw [routes c hr, communication _ _ hr]
  cases a : dropped c
  · simpa [specification, ordinary] using law
  · simp [specification, ordinary, inner]
    rw [miss]
    simp

abbrev two : Dims := ⟨⟨1, 2, 1⟩, 2⟩

def contrast : V two := ![1, -1]

noncomputable def centered (g : Fin 2 → ℝ) : V two := ![(g 0 - g 1) / 2, (g 1 - g 0) / 2]

noncomputable def witness : Local two where
  input _ := contrast
  norm _ := contrast
  projected _ _ := 0
  bias _ := 0
  grad _ := 0
  partialGrad _ _ := 0
  residual r _ := if r = 0 then contrast else 0
  dx _ := centered
  normParams _ _ := 0
  mlpParams _ _ := 0

theorem witness_law (g : V two) :
    inner g (witness.norm 0) =
      inner (witness.dx 0 g) (witness.input 0) + witness.normParams 0 g := by
  simp [witness, inner, centered, contrast, two, Fin.sum_univ_two]
  ring

theorem missed_dx (c : Request) (h : dropped c) :
    witness.dx 0 (eval witness (actual c two).normBack 0 0) = 0 ∧
    witness.dx 0 (eval witness (routed (ordinary c) two).normBack 0 0) = contrast ∧
    ¬paired c witness 0 := by
  have hr : 0 < two.r := by decide
  obtain ⟨⟨b, g⟩, _⟩ := show (c.aux = true ∧ c.gathered = true) ∧ _ from
    (by simpa only [dropped, Bool.and_eq_true] using h)
  rw [adjoint_iff c hr witness 0 witness_law (by intro r; simp [witness, inner]),
      routes _ hr, norm_input _ hr, auxiliary _ hr]
  have extra : extras (ordinary c) witness 0 = contrast := by
    simp [extras, ordinary, b, g, witness]
  rw [extra]
  simp [h, eval, witness, inner, centered, contrast, two,
    Fin.sum_univ_two]
  norm_num

#print axioms witness_law
#print axioms missed_dx
#print axioms communication_mode
#print axioms drop_iff
#print axioms routes
#print axioms metadata
#print axioms matches_iff
#print axioms norm_input_iff
#print axioms adjoint_iff
end NormMLP.Overlap
