-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
import ExtractedGroupedMemory

open LayerMemory
namespace GroupedStorage

structure Request where
  rows : Nat
  inputs : Nat
  outputs : Nat
  external : Nat
  grouped : Bool
  packedBias : Bool
  fused : Bool
  delay : Bool

structure Scratch where
  offsets : Nat
  fwd : Nat
  dx : Nat
  dw : Nat
  db : Nat

def Request.x (r : Request) := 2 * r.rows * r.inputs
def Request.y (r : Request) := 2 * r.rows * r.outputs
def Request.weights (r : Request) := 2 * 3 * r.inputs * r.outputs
def Request.bias (r : Request) := 2 * 3 * r.outputs
def Request.w (r : Request) := if r.fused then 0 else r.weights
def Request.pack (r : Request) := if r.grouped && !r.packedBias then r.bias else 0
def Request.offsets (r : Request) := if r.grouped then 3 * (3 + 1) * 8 + 16 else 0
def Request.start (r : Request) :=
  r.external + r.x + 3 * 8 + r.weights + r.bias + if r.fused then r.weights else 0

def fwdExtra (r : Request) (t : Scratch) :=
  if r.grouped then r.offsets + max t.offsets (r.y + r.pack + t.fwd) else r.y + t.fwd

def bwdExtra (grouped delay : Bool) (x w bias : Nat) (t : Scratch) :=
  if grouped then
    2 * bias + max t.db (bias + x + max t.dx (w + if delay then 0 else t.dw))
  else if delay then
    bias + max t.db (x + max t.dx w)
  else
    x + max t.dx (w + bias + t.dw)

def drainExtra (grouped delay : Bool) (bias : Nat) (t : Scratch) :=
  if delay then t.dw + (if grouped then 0 else bias) else 0

theorem forward_memory (r : Request) (t : Scratch) :
    let f := forward r.y r.pack r.offsets t.offsets t.fwd r.grouped
    valid r.start f ∧ peak r.start f = r.start + fwdExtra r t ∧
    endLive r.start f = r.start + r.y + r.offsets := by
  cases h : r.grouped <;>
    simp [forward, valid, peak, endLive, fwdExtra, Request.offsets, h] <;> omega

private theorem backward_cost (base x w bias o : Nat) (grouped delay : Bool) (t : Scratch) :
    let incoming := base + if grouped then o else 0
    let (b, d) := backward x w bias o t.db t.dx t.dw grouped delay
    let queued := endLive incoming b
    valid incoming b ∧ valid queued d ∧
    peak incoming b = incoming + bwdExtra grouped delay x w bias t ∧
    queued = base + x + w + bias + (if grouped && delay then o else 0) ∧
    peak queued d = queued + drainExtra grouped delay bias t ∧
    endLive queued d = base + x + w + bias := by
  cases grouped <;> cases delay <;>
    simp [backward, valid, peak, endLive, bwdExtra, drainExtra] <;> omega

theorem backward_memory (r : Request) (t : Scratch) :
    let f := forward r.y r.pack r.offsets t.offsets t.fwd r.grouped
    let incoming := endLive r.start f + r.y
    let (b, d) := backward r.x r.w r.bias r.offsets t.db t.dx t.dw r.grouped r.delay
    let queued := endLive incoming b
    let done := r.start + r.y + r.y + r.x + r.w + r.bias
    valid incoming (b ++ d) ∧
    peak incoming b = incoming + bwdExtra r.grouped r.delay r.x r.w r.bias t ∧
    queued = done + (if r.delay then r.offsets else 0) ∧
    peak incoming (b ++ d) = max (incoming + bwdExtra r.grouped r.delay r.x r.w r.bias t)
      (queued + drainExtra r.grouped r.delay r.bias t) ∧
    endLive incoming (b ++ d) = done := by
  have h := backward_cost (r.start + r.y + r.y) r.x r.w r.bias r.offsets r.grouped r.delay t
  have ho : (if r.grouped then r.offsets else 0) = r.offsets := by
    unfold Request.offsets
    cases r.grouped <;> rfl
  have hd : (if r.grouped && r.delay then r.offsets else 0) =
      (if r.delay then r.offsets else 0) := by
    unfold Request.offsets
    cases r.grouped <;> cases r.delay <;> rfl
  simp only [ho, hd] at h
  obtain ⟨hb, hq, hp, hs, hdq, he⟩ := h
  simp only [(forward_memory r t).2.2, Nat.add_right_comm (r.start + r.y) r.offsets r.y,
    valid_append, peak_append, endLive_append]
  exact ⟨⟨hb, hq⟩, hp, hs, by rw [hp, hdq], he⟩

#print axioms forward_memory
#print axioms backward_memory
end GroupedStorage
