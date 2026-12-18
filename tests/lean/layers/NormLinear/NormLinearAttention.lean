-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearAttention
import NormLinearCorrectness

namespace MHA.Sharding
open NormLinearFSDP NormLinearChecked NormMeta

def request (c : Mode) (r : Request) : Request :=
  {r with rms := c.rms, returnNorm := c.extra, w32 := c.w32}

def dims (c : Mode) : Dims := ⟨32, 256, if c.cross then 128 else 256⟩

def reference (c : Mode) (r : Request) (k : Children) (failed : Bool) : Trace :=
  let slots := NormLinearFSDP.expected (request c r) (dims c)
  let tail := k.finish (bf [32, (dims c).n]) (if c.cross then some k.kv else none)
  let outputs := [tail.y] ++ (if c.biasOut then [tail.bias] else []) ++
    (if c.extra then [bf [32,256]] else [])
  ⟨outputs, slots.outputs.drop 2 ++ tail.saved,
    if failed then none else slots.gradients.map (· ++ tail.gradients)⟩

private theorem assembly (c : Mode) (r : Request) (k : Children)
    (layer : Request → Dims → Observation) (failed : Bool)
    (h : layer (request c r) (dims c) =
      let slot := NormLinearFSDP.expected (request c r) (dims c)
      if failed then {slot with gradients := none} else slot) :
    observed c r k layer = reference c r k failed := by
  have flag (b : Bool) : (if b then true else false) = b := by cases b <;> rfl
  rcases c with ⟨_ | _, rms, _ | _, w32, _ | _⟩ <;>
    cases failed <;> simp only [observed, combine, reference, request, dims, flag, Bool.false_eq_true,
      ite_true, ite_false] at h ⊢ <;> rw [h] <;> rfl

theorem real (c : Mode) (r : Request) (k : Children) :
    observed c r k NormLinearFSDP.impl = reference c r k (c.w32 && !r.fp8) :=
  assembly c r k NormLinearFSDP.impl _ (real_result (request c r) (dims c))

theorem predicted (c : Mode) (r : Request) (k : Children) :
    observed c r k NormLinearFSDP.fake = reference c r k false :=
  assembly c r k NormLinearFSDP.fake _ (fake_result (request c r) (dims c))

theorem agree_iff (c : Mode) (r : Request) (k : Children) :
    observed c r k NormLinearFSDP.impl = observed c r k NormLinearFSDP.fake ↔ c.w32 = false ∨ r.fp8 = true := by
  rw [real, predicted]
  cases h : c.w32 <;> cases f : r.fp8 <;>
    simp [reference, NormLinearFSDP.expected]

#print axioms real
#print axioms predicted
#print axioms agree_iff

section Cache

def splitSlots (slots : List Slot) : Observation :=
  ⟨slots.take 19, some (slots.drop 19)⟩

def unsharded (c : Mode) (r : Request) (k : Children) (batch : Option Bool)
    (present : Bool) (layer : Profile → Dims → List Slot) : Trace :=
  observed c r k fun req d => splitSlots (layer
    {NormLinearFSDP.profile req with cache := batch.isSome, first := batch.getD false, present} d)

private theorem detect (c : Mode) (k : Children) (p : Profile) (d : Dims)
    (t : p.train = true) :
    combine c k (splitSlots (NormLinearChecked.impl p d)) =
      combine c k (splitSlots (NormLinearChecked.fake p d)) ↔ mismatch p = false := by
  constructor
  · intro same
    rw [slots, fake_slots] at same
    cases w : p.w32
    · simp [mismatch, w]
    cases q : p.fp8
    · simp [mismatch, q]
    cases cache : p.cache
    · have h := congrArg (fun a : Trace => a.saved[2]?) same
      simp [combine, splitSlots, metadata, t, w, q, cache, fp, quantized] at h
    · have h := congrArg (fun a : Trace => a.saved[0]?) same
      cases first : p.first <;> cases hit : p.present <;>
        simp [combine, splitSlots, metadata, t, w, q, cache, fp, quantized,
          first, hit, mismatch] at h ⊢
  · intro h
    have same := (parity_iff p d).mpr h
    unfold agree at same
    rw [same]

theorem cache_iff (c : Mode) (r : Request) (k : Children) (batch : Option Bool)
    (present : Bool) :
    unsharded c r k batch present NormLinearChecked.impl =
      unsharded c r k batch present NormLinearChecked.fake ↔
      ¬ (r.fp8 ∧ c.w32 ∧ ¬ (batch = some false ∧ present)) := by
  unfold unsharded observed
  rw [detect c k _ _ rfl]
  cases batch with
  | none => simp [mismatch, NormLinearFSDP.profile]
  | some first => simp [mismatch, NormLinearFSDP.profile]

#print axioms cache_iff
end Cache
end MHA.Sharding
