-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPA

namespace DPA

def available (s : Support) : Backend → Bool
  | .flash => s.fa2 || s.fa3 || s.fa4
  | .fused => s.fused
  | .unfused => s.unfused

def preferred (s : Support) (c : Config) : Option Backend :=
  let blackwell := s.sm100 || s.sm103
  let preferFA2 := blackwell && c.thd && c.training && c.dropout && s.fa2
  if s.fused && (blackwell || s.hopper) && !preferFA2 then some .fused
  else if available s .flash then some .flash
  else if s.fused then some .fused
  else if s.unfused then some .unfused
  else none

theorem preference_correct (s : Support) (c : Config) : selected s c = preferred s c := by
  simp only [selected, preferred, available]
  grind

theorem selected_available (s : Support) (c : Config) (b : Backend)
    (h : selected s c = some b) : available s b = true := by
  rw [preference_correct] at h
  unfold preferred at h
  split at h <;> grind [available]

theorem rejection_iff (s : Support) (c : Config) :
    selected s c = none ↔ ∀ b, available s b = false := by
  rw [preference_correct]
  constructor
  · intro h b
    cases b <;> grind [preferred, available]
  · intro h
    have := h .flash
    have := h .fused
    have := h .unfused
    grind [preferred, available]

variable {α β : Type}

def normalizedMask (c : Config) : Mask :=
  let pad := c.padding || c.thd
  if c.causal then
    if c.bottom then (if pad then .padding_causal_bottom_right else .causal_bottom_right)
    else (if pad then .padding_causal else .causal)
  else if pad then .padding
  else if c.arbitrary then .arbitrary
  else .no_mask

def request (c : Config) (a : Inputs α) : Request α :=
  let world := if c.cp then 2 else 1
  let scale := if c.thd then 1 else world
  let maxQ := a.qLen * scale
  let maxKV := (if c.cross then a.kvLen else a.qLen) * scale
  { q := a.q, k := a.k, v := a.v
    layout := if c.thd then "thd_thd_thd" else
      if c.seqFirst then "sbhd_sbhd_sbhd" else "bshd_bshd_bshd"
    mask := normalizedMask c
    tensorMask := if c.thd then .absent else
      if c.padding then (if c.cross then .separate else .shared)
      else if c.arbitrary && !c.causal then .arbitrary else .absent
    diagonal := some (if c.causal then c.bottom else !c.forceLeft)
    window := (if c.windowed then 19 else -1, if c.causal then 0 else if c.windowed then 3 else -1)
    maxQ, maxKV, world
    cuQ := if c.thd then .packedQ else
      if c.padding then (if c.cross then .query else .shared) else .full a.batch maxQ
    cuKV := if c.thd then .packedKV else
      if c.padding then (if c.cross then .memory else .shared) else .full a.batch maxKV }

def arguments (b : Backend) (r : Request α) : Request α :=
  match b with
  | .flash => { r with diagonal := none }
  | .fused => r
  | .unfused => { r with world := 1 }

theorem call_correct (c : Config) (a : Inputs α) (b : Backend) :
    extracted c a b =
      ⟨b, c.checkpoint && b != .flash, arguments b (request c a)⟩ := by
  cases b <;> apply Call.ext <;> try apply Request.ext
  all_goals simp [extracted, arguments, request, normalizedMask] <;> grind

structure Operations (α β : Type) where
  run : Backend → Request α → β
  checkpoint : (Request α → β) → Request α → β

def execute (o : Operations α β) (call : Call α) : β :=
  let f := o.run call.backend
  if call.replay then o.checkpoint f call.request else f call.request

def forward (o : Operations α β) (s : Support) (c : Config) (a : Inputs α) : Option β :=
  (selected s c).map fun b => execute o (extracted c a b)

structure Contracts (o : Operations α β) (valid : Backend → Request α → Prop)
    (attention : Request α → β) : Prop where
  backend : ∀ b r, valid b r → o.run b (arguments b r) = attention r
  checkpoint : ∀ f r, o.checkpoint f r = f r

theorem forward_correct {o : Operations α β} {valid : Backend → Request α → Prop}
    {attention : Request α → β} (ops : Contracts o valid attention)
    (s : Support) (c : Config) (a : Inputs α)
    (supported : ∀ b, available s b → valid b (request c a)) :
    forward o s c a = (preferred s c).map fun _ => attention (request c a) := by
  unfold forward
  rw [← preference_correct]
  cases h : selected s c with
  | none => rfl
  | some b =>
    have ok := ops.backend b _ (supported b (selected_available s c b h))
    simp [call_correct, execute, ops.checkpoint, ok]

theorem padded_lanes [AddMonoid α] (l r : Policy α) (disjoint : l.query → ¬r.query) :
    padded l r =
      ⟨if l.query then l.out else if r.query then r.out else 0,
       if l.query then l.dq else 0, if l.memory then l.dk else 0, if l.memory then l.dv else 0,
       if r.query then r.dq else 0, if r.memory then r.dk else 0, if r.memory then r.dv else 0⟩ := by
  by_cases h : l.query
  · simp [padded, h, disjoint h]
  · simp [padded, h]

#print axioms padded_lanes
#print axioms preference_correct
#print axioms selected_available
#print axioms rejection_iff
#print axioms call_correct
#print axioms forward_correct

end DPA
