-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ConversionsRecipes
import ExtractedConversionsCache

namespace QuantizeCache
open QuantizePublic

inductive Algorithm where
  | off | current | mx | block | nv
  deriving DecidableEq

def kind : Profile → Algorithm
  | .off => .off
  | .current | .power2 => .current
  | .mx8 => .mx
  | .block | .blockFloat | .blockInput | .blockGrad => .block
  | .nv4 | .nvAdaptive | .nvRow => .nv

theorem retained_iff (old new : Profile) :
    retained old new = true ↔ kind new ≠ .off ∧ kind old = kind new := by
  cases old <;> cases new <;> decide

def next (old new : Profile) := if retained old new then old else new

def origin (last : Profile) : List Profile → Profile
  | [] => last
  | p :: rest =>
    if kind last ≠ .off ∧ kind p = kind last then origin p rest else last

private theorem origin_kind (last : Profile) (past : List Profile) :
    kind (origin last past) = kind last := by
  induction past generalizing last with
  | nil => rfl
  | cons p rest ih =>
    rw [origin]
    split
    · next h => exact (ih p).trans h.2
    · rfl

theorem trace (last : Profile) (past : List Profile) :
    (past.reverse ++ [last]).foldl next .off = origin last past := by
  induction past generalizing last with
  | nil => cases last <;> rfl
  | cons p rest ih =>
    rw [List.reverse_cons, List.foldl_append, ih]
    simp only [List.foldl_cons, List.foldl_nil, next, retained_iff, origin_kind, origin]

def descriptors (p : Profile) := (family p).map slots

private theorem descriptors_injective (a b : Profile) : descriptors a = descriptors b ↔ a = b := by
  cases a <;> cases b <;> simp [descriptors, family, slots]

theorem fresh_iff (latest : Profile) (history : List Profile) :
    descriptors ((history ++ [latest]).foldl next .off) = descriptors latest ↔
      origin latest history.reverse = latest := by
  rw [descriptors_injective, ← trace, List.reverse_reverse]

theorem reset (past : List Profile) (latest : Profile) :
    descriptors ((past ++ [.off,latest]).foldl next .off) = descriptors latest := by
  rw [show past ++ [.off, latest] = (past ++ [.off]) ++ [latest] by simp, fresh_iff]
  cases latest <;> simp [origin, kind]

theorem block_gradient_counterexample :
    descriptors ([.blockInput, .blockGrad].foldl next .off) =
      some (.block 2 true, .block 1 true) ∧
    descriptors .blockGrad = some (.block 1 true, .block 2 true) := by
  exact ⟨rfl,rfl⟩

#print axioms retained_iff
#print axioms trace
#print axioms fresh_iff
#print axioms reset
#print axioms block_gradient_counterexample

end QuantizeCache
