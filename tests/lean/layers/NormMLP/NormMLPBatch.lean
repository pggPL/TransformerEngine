-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPBatch

namespace NormMLP.Accumulation
open Joint (Tex TexContracts Vec)
open TELinear Fifo

abbrev Weights (k n h : ℕ) := Mat n k × Mat k h
abbrev Store (k n h : ℕ) := Buffers (Weights k n h) ℝ
abbrev Sample (m k n h : ℕ) := Inputs m k n h
abbrev Events (m k n h : ℕ) := List (Option (Sample m k n h))

def mode : Mode := ⟨true, false⟩
def cfg (gated : Bool) := (plan gated false).cfg

variable {m k n h : ℕ} (p : Layers m k n h) (t₁ : Tex n k) (t₂ : Tex k h) (gated : Bool)

def direction (d : Weights k n h) : Direction m k n h :=
  ⟨0, 0, 0, d.1, 0, d.2, 0⟩

def pairing (s : Store k n h) (d : Weights k n h) :=
  pair s.main1.1 d.1 + pair s.main2.2 d.2

def job (first : Bool) (a : Sample m k n h) : Batch (Weights k n h) ℝ :=
  let v := payload p t₁ t₂ gated first a
  ⟨(v.1, 0), (0, v.2.1), 0, 0, v.2.2, false, false⟩

def program (es : Events m k n h) : List (Action (Weights k n h) ℝ) :=
  es.map fun
  | none => .collect
  | some a => .submit (job p t₁ t₂ gated false a)

def curve (a : Sample m k n h) (d : Weights k n h) (r : ℝ) :=
  loss a (python p t₁ t₂ (cfg gated) (perturb a (direction d) r))

def slope (a : Sample m k n h) (d : Weights k n h) :=
  dot (python p t₁ t₂ (cfg gated) a) (direction d)

theorem payloads (a : Sample m k n h) (first : Bool) :
    let r := python p t₁ t₂ (cfg gated) a
    payload p t₁ t₂ gated first a = (r.dw₁.getD 0, r.dw₂.getD 0, first) := by
  cases gated <;> cases first <;> rfl

theorem single (a : Sample m k n h) (s : Store k n h) (first : Bool) (d : Weights k n h) :
    pairing (commit mode s (job p t₁ t₂ gated first a)) d =
      (if first then 0 else pairing s d) + slope p t₁ t₂ gated a d := by
  cases first <;> simp [pairing, commit, job, mode, payloads, slope, dot, direction, inner, pair,
    add_mul, Finset.sum_add_distrib]
  ring

private theorem remaining (es : Events m k n h) (s : Store k n h) (d : Weights k n h) :
    pairing (contributions mode s (program p t₁ t₂ gated es)) d =
      pairing s d + ((es.filterMap id).map fun a => slope p t₁ t₂ gated a d).sum := by
  induction es generalizing s with
  | nil => simp [program, contributions]
  | cons e es ih =>
    cases e with
    | none => exact ih s
    | some a =>
      let next := commit mode s (job p t₁ t₂ gated false a)
      change pairing (contributions mode next (program p t₁ t₂ gated es)) d = _
      rw [ih]
      simp [next, single, add_assoc]

private theorem tangent (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (xs : List (Sample m k n h)) (d : Weights k n h)
    (ha : ∀ a ∈ xs, ActContract p (cfg gated).act (preAct p (cfg gated) a)) :
    HasDerivAt (fun r => (xs.map fun a => curve p t₁ t₂ gated a d r).sum)
      (xs.map fun a => slope p t₁ t₂ gated a d).sum 0 := by
  induction xs with
  | nil => simpa using (hasDerivAt_const (0 : ℝ) (0 : ℝ))
  | cons a xs ih =>
    have hn : NormContract p (cfg gated) a (direction d) := by
      refine ⟨0, ?_, ?_⟩
      · intro i j
        have const (r : ℝ) :
            normalize p (cfg gated) (perturb a (direction d) r) = normalize p (cfg gated) a := by
          unfold normalize perturb direction
          dsimp only
          have sx : shift a.x 0 r = a.x := by funext u v; simp [shift]
          have sb (x : Vec k) : slide x 0 r = x := by funext u; simp [slide]
          rw [sx, sb, sb]
        simpa only [const, Pi.zero_apply] using
          (hasDerivAt_const (0 : ℝ) ((normalize p (cfg gated) a).y i j))
      · intro g
        simp [direction, pair, inner]
    have h := derivative h₁ h₂ p (cfg gated) a (direction d)
      (by simp [missing, cfg, plan, Joined.run]) (by simp [cfg, plan, Joined.run])
      (by simp [cfg, plan, Joined.run]) hn (ha a (by simp))
    simp only [List.map_cons, List.sum_cons]
    exact h.fun_add (ih (fun x hx => ha x (List.mem_cons_of_mem _ hx)))

def balanced : Nat → Events m k n h → Prop
  | count, [] => count = 0
  | count, some _ :: es => balanced (count + 1) es
  | count, none :: es => 0 < count ∧ balanced (count - 1) es

private theorem drains (es : Events m k n h) (s : Logical (Weights k n h) ℝ)
    (legal : balanced s.pending.length es) :
    ∃ z, Fifo.run (Fifo.reference mode) s (program p t₁ t₂ gated es) = some ⟨z, []⟩ := by
  induction es generalizing s with
  | nil =>
    rcases s with ⟨b, q⟩
    simp [balanced] at legal
    subst q
    exact ⟨b, rfl⟩
  | cons e es ih =>
    cases e with
    | some a =>
      apply ih {s with pending := s.pending ++ [job p t₁ t₂ gated false a]}
      simpa [balanced] using legal
    | none =>
      rcases s with ⟨b, q⟩
      cases q with
      | nil => simp [balanced] at legal
      | cons x q =>
        apply ih ⟨commit mode b x, q⟩
        simpa [balanced] using legal

theorem batch (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (s : Store k n h) (a : Sample m k n h) (es : Events m k n h)
    (ha : ∀ x ∈ a :: es.filterMap id, ActContract p (cfg gated).act (preAct p (cfg gated) x))
    (legal : balanced 1 es) :
    ∃ out : Store k n h, Fifo.run (step mode) ⟨s, []⟩
      (.submit (job p t₁ t₂ gated true a) :: program p t₁ t₂ gated es) = some ⟨out, []⟩ ∧
    ∀ d : Weights k n h,
    HasDerivAt (fun r => ((a :: es.filterMap id).map fun x => curve p t₁ t₂ gated x d r).sum)
      (pair out.main1.1 d.1 + pair out.main2.2 d.2) 0 := by
  obtain ⟨z, done⟩ := drains p t₁ t₂ gated es ⟨s, [job p t₁ t₂ gated true a]⟩ legal
  refine ⟨_, complete mode s (.submit (job p t₁ t₂ gated true a) ::
    program p t₁ t₂ gated es) z done, ?_⟩
  intro d
  let next := commit mode s (job p t₁ t₂ gated true a)
  change HasDerivAt _ (pairing (contributions mode next (program p t₁ t₂ gated es)) d) _
  rw [remaining]
  simpa only [next, single, ↓reduceIte, zero_add, List.map_cons, List.sum_cons] using
    tangent p t₁ t₂ gated h₁ h₂ (a :: es.filterMap id) d ha

#print axioms payloads
#print axioms single
#print axioms batch
end NormMLP.Accumulation
