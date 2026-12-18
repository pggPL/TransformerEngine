-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPMemory

namespace NormMLPMemory
open LayerMemory

structure Shape where
  tokens : Nat
  hidden : Nat
  ffn : Nat
  gated : Bool
  rms : Bool
  bias : Bool
  returnBias : Bool

def Shape.firstWidth (s : Shape) := if s.gated then 2 * s.ffn else s.ffn

def Shape.normParams (s : Shape) := (if s.rms then 1 else 2) * s.hidden * 2

def Shape.parameters (s : Shape) :=
  s.normParams + (s.firstWidth + s.ffn) * s.hidden * 2 +
    if s.bias then (s.firstWidth + s.hidden) * 2 else 0

def Shape.entry (s : Shape) (other : Nat) :=
  other + s.parameters + s.tokens * s.hidden * 2

def Shape.costs (s : Shape) (fusion : Bool) (scratch : Bytes) : Bytes :=
  { scratch with
    x := s.tokens * s.hidden * 2
    stats := s.tokens * (if s.rms then 1 else 2) * 4
    z := s.tokens * s.firstWidth * 2
    v := s.tokens * s.ffn * 2
    fusedBias := if fusion && s.bias then s.firstWidth * 2 else 0
    w1 := s.firstWidth * s.hidden * 2 + if !fusion && s.bias then s.firstWidth * 2 else 0
    w2 := s.ffn * s.hidden * 2 + if s.bias && !s.returnBias then s.hidden * 2 else 0
    grad := s.tokens * s.hidden * 2 + s.normParams }

def outputs (b : Bytes) (aux : Bool) := b.x + if aux then b.x else 0

def saved (b : Bytes) (cp aux : Bool) :=
  if cp then 0 else b.stats + b.z + b.v + if aux then 0 else b.x

def Shape.incoming (s : Shape) (aux : Bool) :=
  (if aux then 2 else 1) * s.tokens * s.hidden * 2 +
    if s.bias && s.returnBias then s.hidden * 2 else 0

def gradients (b : Bytes) := b.w1 + b.w2 + b.fusedBias + b.grad

def fwdPeak (b : Bytes) (cp fusion : Bool) :=
  let n := b.x + b.stats
  let zLive := if cp && !fusion then 0 else b.z
  max (n + b.norm) <| max (n + b.z + b.first) <|
  max (n + b.z + b.v + b.act) (n + zLive + b.v + b.x + b.second)

def bwdPeak (b : Bytes) (cp aux : Bool) :=
  let n := b.x + b.stats
  let replay := if cp && aux then b.x else 0
  let d2 := replay + n + b.z + b.v + b.v
  let act := replay + n + b.z + b.v + b.w2 + b.z + b.fusedBias
  let d1 := replay + n + b.v + b.w2 + b.z + b.fusedBias + b.x
  let dn := b.stats + b.v + b.w2 + b.fusedBias + b.w1 + b.x + if aux then b.x + b.x else 0
  let last := dn + b.grad + b.dNorm
  let grad := max (d2 + b.dSecond) <| max (d2 + b.w2 + b.wSecond) <|
    max (act + b.dAct) <| max (d1 + b.dFirst) <| max (d1 + b.w1 + b.wFirst)
      (if aux then max (dn + b.plus) last else last)
  if cp then
    max (replay + n + b.norm) <| max (replay + n + b.z + b.first) <|
    max (replay + n + b.z + b.v + b.act) grad
  else grad

private theorem last_step (n : Nat) (s : Step) : peak n [s] = n + s.alloc + s.temp := by
  simp only [peak]
  omega

private theorem next_step (n : Nat) (s t : Step) (xs : List Step) :
    peak n (s :: t :: xs) =
      max (n + s.alloc + s.temp) (peak (n + s.alloc - s.free) (t :: xs)) := rfl

private theorem add_max (x y z : Nat) : x + max y z = max (x + y) (x + z) := by omega

private theorem maxEq {a b c d : Nat} (h : a = b) (h' : c = d) : max a c = max b d := by
  rw [h, h']

set_option maxHeartbeats 1500000 in
theorem forward_exact (b : Bytes) (cp aux fusion : Bool) (base : Nat) :
    let fs := forward b cp aux fusion
    valid base fs ∧ endLive base fs = base + outputs b aux + saved b cp aux ∧
    peak base fs = base + fwdPeak b cp fusion := by
  cases cp <;> cases aux <;> cases fusion <;>
    simp [forward, valid, endLive, outputs, saved, fwdPeak, last_step, next_step, add_max,
      -Nat.add_max_add_left] <;>
    repeat' first | apply And.intro | apply maxEq | omega

set_option maxHeartbeats 3500000 in
theorem backward_exact (b : Bytes) (cp aux fusion : Bool) (base incoming : Nat) :
    let bs := backward b cp aux fusion
    let start := endLive base (forward b cp aux fusion) + incoming
    valid start bs ∧
    endLive start bs = base + outputs b aux + incoming + gradients b ∧
    peak start bs = base + b.x + incoming + bwdPeak b cp aux := by
  have hf := (forward_exact b cp aux fusion base).2.1
  cases cp <;> cases aux <;> cases fusion <;>
    simp [hf, backward, valid, endLive, outputs, saved, gradients, bwdPeak, last_step,
      next_step, add_max, -Nat.add_max_add_left] <;>
    repeat' first | apply And.intro | apply maxEq | omega

#print axioms forward_exact
#print axioms backward_exact

def bwdExtra (b : Bytes) (cp aux : Bool) :=
  bwdPeak b cp aux - (saved b cp aux + if aux then b.x else 0)

theorem memory (s : Shape) (other : Nat) (scratch : Bytes) (cp aux fusion : Bool) :
    let b := s.costs fusion scratch
    let base := s.entry other
    let fs := forward b cp aux fusion
    let bs := backward b cp aux fusion
    let start := endLive base fs + s.incoming aux
    let pass := if s.bias && s.returnBias then s.hidden * 2 else 0
    peak base (fs ++ ⟨s.incoming aux, 0, 0⟩ :: bs) =
      max (base + fwdPeak b cp fusion) (start + bwdExtra b cp aux) ∧
    gradients b + pass = s.parameters + b.x := by
  intro b base fs bs start pass
  have ⟨_, ef, pf⟩ := forward_exact b cp aux fusion base
  have ⟨_, _, pb⟩ := backward_exact b cp aux fusion base (s.incoming aux)
  have lower := live_le_peak start bs
  change peak start bs = _ at pb
  change endLive base fs = _ at ef
  change peak base fs = _ at pf
  constructor
  · rw [training_peak, pf]
    change max _ (peak start bs) = _
    apply maxEq rfl
    unfold bwdExtra
    unfold start at *
    unfold outputs at ef
    omega
  · cases b₁ : s.bias <;> cases b₂ : s.returnBias <;> cases fusion <;>
      simp [gradients, b, Shape.costs, Shape.parameters, pass, b₁, b₂, Nat.add_mul] <;> omega

#print axioms memory

end NormMLPMemory
