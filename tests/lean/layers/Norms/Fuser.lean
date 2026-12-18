-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedFuser

namespace TEFuser

variable {T : Type}

theorem gate_correct (compiling registered badKw extras opaqueOK childOK : Bool) :
    useCustom compiling registered badKw extras opaqueOK childOK =
      (compiling && registered && !badKw && !extras && opaqueOK && childOK) := by
  cases compiling <;> cases registered <;> cases badKw <;> cases extras <;>
    cases opaqueOK <;> cases childOK <;> rfl

structure Group where
  badKw : Bool
  extras : Bool
  frozen : Bool
  childOK : Bool

def permits (backward : Bool) (gs : List Group) :=
  gs.foldr (fun g tail => checkGroup backward g.badKw g.extras g.frozen g.childOK tail) true

theorem permits_iff (backward : Bool) (gs : List Group) :
    permits backward gs = true ↔ ∀ g ∈ gs, g.badKw = false ∧ g.extras = false ∧
      ((backward = true ∧ g.frozen = true) ∨ g.childOK = true) := by
  have step (badKw extras frozen childOK tailOK : Bool) :
      checkGroup backward badKw extras frozen childOK tailOK =
        (!badKw && !extras && ((backward && frozen) || childOK) && tailOK) := by
    cases backward <;> cases badKw <;> cases extras <;> cases frozen <;>
      cases childOK <;> cases tailOK <;> rfl
  induction gs with
  | nil => simp [permits]
  | cons g gs ih =>
    change checkGroup backward g.badKw g.extras g.frozen g.childOK (permits backward gs) = true ↔ _
    simp [step, ih, and_assoc]

theorem unregistered (compiling badKw extras opaqueOK childOK : Bool) (eager compiled : T) :
    run (useCustom compiling false badKw extras opaqueOK childOK) eager compiled = eager := by
  simp [gate_correct, run]

theorem metadata (custom : Bool) (eager real fake : T) (h : real = fake) :
    run custom eager real = run custom eager fake := by rw [h]

theorem dx_correct (g : T) (grad : Option T) : dx g grad = grad.getD g := by
  cases grad <;> rfl

theorem pass_correct (compiling registered badKw extras opaqueOK childOK : Bool)
    (eager real fake : T) (h : real = fake) :
    run (useCustom compiling registered badKw extras opaqueOK childOK) eager real =
      if compiling && registered && !badKw && !extras && opaqueOK && childOK then fake else eager := by
  rw [gate_correct, metadata _ _ _ _ h]
  rfl

def unpack (flat : List T) (spans : List (Nat × Nat)) :=
  spans.map fun (start, stop) => (flat.drop start).take (stop - start)

private theorem unpack_after (prior : List T) (chunks : List (List T)) :
    unpack (prior ++ chunks.flatten) (ranges prior.length (chunks.map List.length)) = chunks := by
  induction chunks generalizing prior with
  | nil => simp [ranges, unpack]
  | cons chunk chunks ih =>
    have tail := ih (prior ++ chunk)
    simp only [List.append_assoc, List.length_append, unpack] at tail
    simp [ranges, unpack, tail]

theorem payload_roundtrip (chunks : List (List T)) :
    unpack chunks.flatten (ranges 0 (chunks.map List.length)) = chunks := by
  simpa using unpack_after [] chunks

theorem saved_ranges (prior : List T) (chunks : List (List T)) (i : Nat) :
    (unpack (prior ++ chunks.flatten) (ranges prior.length (chunks.map List.length)))[i]? =
      chunks[i]? := by rw [unpack_after]

#print axioms gate_correct
#print axioms permits_iff
#print axioms metadata
#print axioms pass_correct
#print axioms unregistered
#print axioms dx_correct
#print axioms payload_roundtrip
#print axioms saved_ranges
end TEFuser
