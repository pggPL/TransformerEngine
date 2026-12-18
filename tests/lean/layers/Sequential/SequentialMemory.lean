-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
import ExtractedSequentialMemory
import Sequential

namespace SeqStorage
open LayerMemory TESequential

variable {A B : Type}

structure Cost where
  primary : Nat
  saved : Nat
  side : Nat
  fwdScratch : Nat
  dx : Nat
  grads : Nat
  bwdScratch : Nat

structure Call extends Cost where
  fused : Bool

private def record : Children A B (List (Group A B)) where
  arity _ := 0
  plain b xs := xs ++ [.inr b]
  fused ops xs _ := (xs ++ [.inl ops], [])

def visited (ops : List (Op A B)) :=
  (pyForward record ops ⟨[], [], []⟩).x

theorem visited_groups (ops : List (Op A B)) : visited ops = pyGroups ops := by
  have aux (gs : List (Group A B)) (s : State (List (Group A B))) :
      (gs.foldl (pyStep record) s).x = s.x ++ gs := by
    induction gs generalizing s with
    | nil => simp
    | cons g gs ih =>
      rw [List.foldl_cons, ih]
      cases g <;> simp [pyStep, record]
  simpa [visited, pyForward] using aux (pyGroups ops) ⟨[], [], []⟩

theorem visited_order (ops : List (Op A B)) : (visited ops).flatMap expand = ops := by
  rw [visited_groups, order_preserved]

def calls (child : Group A B → Cost) (ops : List (Op A B)) : List Call :=
  (visited ops).map fun g => ⟨child g, g.isLeft⟩

def held : Pending → Nat
  | .plain x old => x + old
  | .fused x => x

def current : Pending → Nat
  | .plain x _ | .fused x => x

def stale : Pending → Nat
  | .plain _ old => old
  | .fused _ => 0

def fwd : Pending → List Call → List Step
  | p, [] => [⟨0, 0, stale p⟩]
  | p, c :: cs =>
    let t := transition p c.fused c.primary
    ⟨0, 0, t.1⟩ :: ⟨c.primary + c.saved + c.side, c.fwdScratch, t.2.1⟩ :: fwd t.2.2 cs

def bwd : Nat → List Call → List Step
  | _, [] => []
  | g, c :: cs => ⟨c.dx + c.grads, c.bwdScratch, g + c.saved⟩ :: bwd c.dx cs

def total (field : Call → Nat) (cs : List Call) := (cs.map field).sum

def last (field : Call → Nat) : Nat → List Call → Nat
  | initial, [] => initial
  | _, c :: cs => last field (field c) cs

def next (p : Pending) (c : Call) : Pending :=
  if c.fused then .fused c.primary else
    .plain c.primary (match p with | .plain _ old => old | .fused x => x)

def forwardExtra : Pending → List Call → Nat
  | p, [] => held p
  | p, c :: cs =>
    let prior := if c.fused then current p else held p
    max (held p) (c.saved + c.side +
      max (prior + c.primary + c.fwdScratch) (forwardExtra (next p c) cs))

def reversePeak : Nat → List Call → Nat
  | g, [] => g
  | g, c :: cs =>
    c.grads + max (total (·.saved) (c :: cs) + g + c.dx + c.bwdScratch) (reversePeak c.dx cs)

private theorem forward_trace (base : Nat) (p : Pending) (cs : List Call) :
    valid (base + held p) (fwd p cs) ∧
    peak (base + held p) (fwd p cs) = base + forwardExtra p cs ∧
    endLive (base + held p) (fwd p cs) =
      base + total (·.saved) cs + total (·.side) cs + last (·.primary) (current p) cs := by
  induction cs generalizing p base with
  | nil => cases p <;> simp [fwd, held, current, stale, total, last, forwardExtra, valid, peak, endLive] <;> omega
  | cons c cs ih =>
    have tail := ih (base + c.saved + c.side) (next p c)
    have balance :
        base + held p + 0 - (transition p c.fused c.primary).1 +
            (c.primary + c.saved + c.side) - (transition p c.fused c.primary).2.1 =
          base + c.saved + c.side + held (next p c) := by
      cases p <;> cases f : c.fused <;> simp [held, transition, next, f] <;> omega
    have same : (transition p c.fused c.primary).2.2 = next p c := by
      cases p <;> cases f : c.fused <;> simp [transition, next, f]
    simp only [fwd, valid, peak, endLive, same, balance, tail.1, tail.2.1, tail.2.2, forwardExtra, last]
    cases p <;> cases f : c.fused <;>
      simp [held, current, next, transition, total, f] <;> omega

private theorem reverse_trace (base g : Nat) (cs : List Call) :
    valid (base + total (·.saved) cs + g) (bwd g cs) ∧
    peak (base + total (·.saved) cs + g) (bwd g cs) = base + reversePeak g cs ∧
    endLive (base + total (·.saved) cs + g) (bwd g cs) =
      base + total (·.grads) cs + last (·.dx) g cs := by
  induction cs generalizing base g with
  | nil => simp [bwd, total, last, reversePeak, valid, peak, endLive]
  | cons c cs ih =>
    have tail := ih (base + c.grads) c.dx
    have balance : base + total (·.saved) (c :: cs) + g + (c.dx + c.grads) - (g + c.saved) =
        base + c.grads + total (·.saved) cs + c.dx := by simp [total]; omega
    simp only [bwd, valid, peak, endLive, balance, tail.1, tail.2.1, tail.2.2, last, reversePeak]
    simp [total]
    omega

def start : Pending := .plain 0 0
def retained (cs : List Call) :=
  total (·.saved) cs + total (·.side) cs + last (·.primary) 0 cs

theorem forward_memory (entry : Nat) (child : Group A B → Cost) (ops : List (Op A B)) :
    let cs := calls child ops
    valid entry (fwd start cs) ∧ peak entry (fwd start cs) = entry + forwardExtra start cs ∧
    endLive entry (fwd start cs) = entry + retained cs := by
  simpa [retained, start, held, current, Nat.add_assoc] using forward_trace entry start (calls child ops)

def backwardExtra (cs : List Call) := reversePeak 0 cs.reverse - total (·.saved) cs

theorem backward_memory (entry incoming : Nat) (child : Group A B → Cost) (ops : List (Op A B)) :
    let cs := calls child ops
    let before := endLive entry (fwd start cs) + incoming
    let trace := bwd 0 cs.reverse
    valid before trace ∧ peak before trace = before + backwardExtra cs ∧
    endLive before trace =
      entry + total (·.side) cs + last (·.primary) 0 cs + incoming +
      total (·.grads) cs + last (·.dx) 0 cs.reverse := by
  let cs := calls child ops
  let base := entry + total (·.side) cs + last (·.primary) 0 cs + incoming
  have ready : endLive entry (fwd start cs) + incoming = base + total (·.saved) cs := by
    have h := (forward_memory entry child ops).2.2
    change endLive entry (fwd start cs) = entry + retained cs at h
    rw [h]
    unfold base retained
    omega
  have run := reverse_trace base 0 cs.reverse
  simp [total] at run
  have bound := live_le_peak (base + total (·.saved) cs) (bwd 0 cs.reverse)
  simp only [show calls child ops = cs from rfl, ready, backwardExtra]
  unfold total at *
  exact ⟨run.1, by omega, run.2.2⟩

#print axioms visited_order
#print axioms forward_memory
#print axioms backward_memory
end SeqStorage
