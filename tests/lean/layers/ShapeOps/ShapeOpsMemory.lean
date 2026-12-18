-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedShapeOpsMemory

namespace ShapeOpsMemory
open LayerMemory

def entry (m : Memory) (op : Op) :=
  m.ambient + m.bytes + if op = .add then m.bytes else 0

def cotangents (m : Memory) (c : Config) (op : Op) :=
  if !c.grad then 0 else if op == .fork && c.consumed then 2 * m.bytes else m.bytes

structure Cost where
  retained : Nat
  scratch : Nat

def Cost.delta (c : Cost) := c.retained + c.scratch

def reshape (m : Memory) (copy : Bool) : Cost :=
  if copy then ⟨m.bytes, m.copy⟩ else ⟨0, 0⟩

def addition (m : Memory) (inPlace : Bool) : Cost :=
  if inPlace then ⟨0, m.into⟩ else ⟨m.bytes, m.add⟩

def forward (m : Memory) (c : Config) : Op → Cost
  | .reshape => reshape m c.copyForward
  | .add => addition m c.inPlace
  | _ => ⟨0, 0⟩

def backward (m : Memory) (c : Config) (op : Op) : Cost :=
  if !c.grad then ⟨0, 0⟩
  else if op = .reshape then reshape m c.copyBackward
  else if op == .fork && c.consumed then addition m c.inPlace
  else ⟨0, 0⟩

theorem storage_counts (m : Memory) (c : Config) (op : Op) :
    let t := extracted m c op
    m.ambient + t.inputs * m.bytes = entry m op ∧
    t.incoming * m.bytes = cotangents m c op := by
  cases op <;> cases g : c.grad <;> cases u : c.consumed <;>
    simp [entry, cotangents, extracted, g, u] <;> omega

def Fits (live : Nat) (xs : List Step) (cost : Cost) : Prop :=
  valid live xs ∧ peak live xs = live + cost.delta ∧
  endLive live xs = live + cost.retained

theorem forward_cost (m : Memory) (c : Config) (op : Op) (live : Nat) :
    Fits live (extracted m c op).forward (forward m c op) := by
  cases op <;> cases f : c.copyForward <;> cases i : c.inPlace <;>
    simp [Fits, extracted, forward, reshape, addition, Cost.delta, f, i, valid, peak, endLive] <;>
    omega

theorem backward_cost (m : Memory) (c : Config) (op : Op) (live : Nat) :
    Fits live (extracted m c op).backward (backward m c op) := by
  cases op <;> cases g : c.grad <;> cases b : c.copyBackward <;>
    cases u : c.consumed <;> cases i : c.inPlace <;>
    simp [Fits, extracted, backward, reshape, addition, Cost.delta, g, b, u, i, valid, peak,
      endLive] <;> omega

def backwardEntry (m : Memory) (c : Config) (op : Op) :=
  entry m op + (forward m c op).retained + cotangents m c op

theorem peaks (m : Memory) (c : Config) (op : Op) :
    let t := extracted m c op
    let x := m.ambient + t.inputs * m.bytes
    let g := endLive x t.forward + t.incoming * m.bytes
    valid x t.forward ∧ valid g t.backward ∧
    peak x t.forward = entry m op + (forward m c op).delta ∧
    g = backwardEntry m c op ∧
    peak g t.backward = backwardEntry m c op + (backward m c op).delta ∧
    endLive g t.backward = backwardEntry m c op + (backward m c op).retained := by
  dsimp only
  obtain ⟨hx, hg⟩ := storage_counts m c op
  obtain ⟨vf, pf, ef⟩ := forward_cost m c op (entry m op)
  obtain ⟨vb, pb, eb⟩ := backward_cost m c op (backwardEntry m c op)
  rw [hx, ef, hg]
  exact ⟨vf, vb, pf, rfl, pb, eb⟩

theorem training_bound (m : Memory) (c : Config) (op : Op)
    {live dy : Nat} {f d : List Step} (hx : live ≤ entry m op) (hg : dy ≤ cotangents m c op)
    (hf : covers (extracted m c op).forward f) (hd : covers (extracted m c op).backward d) :
    peak live (f ++ ⟨dy, 0, 0⟩ :: d) ≤
      max (entry m op + (forward m c op).delta)
          (backwardEntry m c op + (backward m c op).delta) := by
  obtain ⟨_, _, pf, _, pd, _⟩ := peaks m c op
  obtain ⟨x, g⟩ := storage_counts m c op
  rw [x] at pf
  rw [x, g] at pd
  have bound := training_peak_bound hx hg hf hd
  rw [pf, pd] at bound
  exact bound

#print axioms storage_counts
#print axioms forward_cost
#print axioms backward_cost
#print axioms peaks
#print axioms training_bound

end ShapeOpsMemory
