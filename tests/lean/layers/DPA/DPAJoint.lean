-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import DPACorrectness
import ExtractedDPAJoint
import Mathlib.Algebra.BigOperators.Group.List.Basic

namespace DPAProof.Joint

def ValidConfig (c : Profile) : Prop := ¬c.groups ∧ ¬c.dim ∧ ¬c.miss

theorem admissible (c : Profile) : ValidConfig c ↔ accepted c := by
  simp only [ValidConfig, accepted]
  grind

theorem nonempty : ∃ c, ValidConfig c ∧ accepted c := by
  refine ⟨⟨true, true, false, false, true, false, false, false⟩, ?_, by decide⟩
  simp [ValidConfig]

abbrev Metadata := List (Option Meta)

def observations (c : Profile) := (real c, compiled c, fake c)

def reference (c : Profile) := expected dimensions (flags c) (.bshd, .plain)

theorem slots (c : Profile) : observations c = (reference c, reference c, reference c) := by
  obtain ⟨r, f, b⟩ := metadata dimensions (flags c) (.bshd, .plain)
  exact congrArg₂ Prod.mk r (congrArg₂ Prod.mk b f)

variable {T R : Type} [Zero T]

def attempt (c : Profile) (route : Route) (o : Native T) (x : Args T) (g : T) :
    Option (Result T × Metadata × Metadata × Metadata) :=
  if accepted c then
    let r := match route with
      | .compiled => values o c x g
      | .direct => eager o c x g
      | .recompute => checkpoint o c x g
    some (r, observations c)
  else none

theorem execution (c : Profile) (route : Route) (o : Native T) (x : Args T) (g : T) :
    attempt c route o x g =
      if accepted c then some (applyRoute route o (flags c) x g, observations c) else none := by
  cases route <;> rfl

variable [Zero R] [Add R]

theorem public_contract {o : Native T} {attention : Args T → T} {jvp : Args T → Args T → T}
    {pair : T → T → R} (h : Contracts o attention jvp pair)
    (c : Profile) (route : Route) (x v : Args T) (g : T) :
    let a := active (flags c) x
    let d := active (flags c) v
    let m := reference c
    ValidConfig c ↔ ∃ r : Result T,
      attempt c route o x g = some (r, m, m, m) ∧ r.out = attention a ∧
      r.dx = active (flags c) (o.pull a (attention a) g) ∧
      sumPair pair r.dx v = pair g (jvp a d) := by
  dsimp only
  rw [admissible, execution]
  constructor
  · intro ok
    have result := forward_adjoint h route (flags c) x v g
    refine ⟨applyRoute route o (flags c) x g, ?_, result.1, ?_, result.2⟩
    · simp [ok, slots]
    · simp [routes, h.forward]
  · rintro ⟨r, run, _⟩
    split at run
    · assumption
    · contradiction

#print axioms admissible
#print axioms nonempty
#print axioms slots
#print axioms execution
#print axioms public_contract

section Accumulation

structure Batch (U : Type) where
  route : Route
  x : Args U
  g : U

variable {U S : Type} [AddCommMonoid U] [AddCommMonoid S]
variable (c : Profile) (o : Native U) (theta : U)

def contribution (b : Batch U) : U :=
  match attempt c b.route o {b.x with offset := theta} b.g with
  | some (r, _) => r.dx.offset
  | none => 0

def accumulated (bs : List (Batch U)) := (bs.map (contribution c o theta)).sum

theorem order_independent {bs cs : List (Batch U)} (order : bs.Perm cs) :
    accumulated c o theta bs = accumulated c o theta cs :=
  (order.map (contribution c o theta)).sum_eq

variable {o} {attention : Args U → U} {jvp : Args U → Args U → U} {pair : U → U → S}

theorem offset_derivative (h : Contracts o attention jvp pair)
    (linear : ∀ a b d, pair (a + b) d = pair a d + pair b d)
    (valid : ValidConfig c) (learned : c.offset) (d : U) (bs : List (Batch U)) :
    pair (accumulated c o theta bs) d =
      (bs.map fun b => pair b.g
        (jvp (active (flags c) {b.x with offset := theta}) ⟨0, 0, 0, 0, d⟩)).sum := by
  induction bs with
  | nil => simp [accumulated, h.zeroLeft]
  | cons b bs ih =>
    obtain ⟨r, ran, _, _, adj⟩ :=
      (public_contract h c b.route {b.x with offset := theta} ⟨0, 0, 0, 0, d⟩ b.g).mp valid
    have step : contribution c o theta b = r.dx.offset := by simp [contribution, ran]
    have dir : active (flags c) (⟨0, 0, 0, 0, d⟩ : Args U) = ⟨0, 0, 0, 0, d⟩ := by
      simp [active, flags, learned]
    rw [dir] at adj
    simp only [sumPair, h.zeroRight, zero_add] at adj
    unfold accumulated at ih ⊢
    simp only [List.map_cons, List.sum_cons, linear, step, ih, adj]

#print axioms order_independent
#print axioms offset_derivative

end Accumulation

end DPAProof.Joint
