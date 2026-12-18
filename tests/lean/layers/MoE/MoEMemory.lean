-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoEMemory

namespace MoEMemory
open LayerMemory

structure Shape where
  tokens : Nat
  rows : Nat
  hidden : Nat
  topK : Nat

def Shape.source (s : Shape) := 2 * s.tokens * s.hidden
def Shape.expert (s : Shape) := 2 * s.rows * s.hidden
def Shape.routes (s : Shape) := s.tokens * s.topK

structure Storage where
  baseline : Nat
  quantized : Nat
  dequantScratch : Nat
  forwardScratch : Nat
  backwardScratch : Nat

structure Bytes where
  entry : Nat
  retained : Nat
  forwardExtra : Nat
  incoming : Nat
  grads : Nat
  backwardExtra : Nat

def Bytes.checked (b : Bytes) (fwd bwd : List Step) : Prop :=
  let start := endLive b.entry fwd + b.incoming
  valid b.entry fwd ∧ endLive b.entry fwd = b.entry + b.retained ∧
  peak b.entry fwd = b.entry + b.forwardExtra ∧
  valid start bwd ∧ endLive start bwd = start + b.grads ∧
  peak start bwd = start + b.backwardExtra

def dispatchBytes (s : Shape) (b : Storage) (quant missing : Bool) : Bytes :=
  let received := s.expert + 4 * s.rows
  let grads := s.source + 4 * s.routes
  let fallback := if missing then 4 * s.rows else 0
  let payload := if quant then b.quantized else s.expert
  let routeGrad := if missing then 0 else 4 * s.rows
  let native := fallback + grads + b.backwardScratch
  ⟨b.baseline + s.source + 12 * s.routes, received, received + b.forwardScratch,
   payload + routeGrad, grads,
   if quant then s.expert + max b.dequantScratch native else native⟩

def combineBytes (s : Shape) (b : Storage) (quant : Bool) : Bytes :=
  let payload := if quant then b.quantized else s.expert
  let native := s.source + b.forwardScratch
  ⟨b.baseline + payload + 8 * s.routes, s.source,
   if quant then s.expert + max b.dequantScratch native else native,
   s.source, s.expert, s.expert + b.backwardScratch⟩

theorem dispatch_memory (s : Shape) (b : Storage) (quant missing : Bool) :
    let copy := if quant then s.expert else 0
    let fill := if missing then 4 * s.rows else 0
    (dispatchBytes s b quant missing).checked
      (dispatchF ⟨s.expert + 4 * s.rows, b.forwardScratch, 0⟩)
      (dispatchB quant missing ⟨s.expert, b.dequantScratch, 0⟩ ⟨4 * s.rows, 0, 0⟩
        ⟨s.source + 4 * s.routes, b.backwardScratch, copy + fill⟩) := by
  cases quant <;> cases missing <;>
    simp [Bytes.checked, dispatchBytes, dispatchF, dispatchB, valid, endLive, peak] <;> omega

theorem combine_memory (s : Shape) (b : Storage) (quant : Bool) :
    let copy := if quant then s.expert else 0
    (combineBytes s b quant).checked
      (combineF quant ⟨s.expert, b.dequantScratch, 0⟩ ⟨s.source, b.forwardScratch, copy⟩)
      (combineB ⟨s.expert, b.backwardScratch, 0⟩) := by
  cases quant <;>
    simp [Bytes.checked, combineBytes, combineF, combineB, valid, endLive, peak] <;> omega

#print axioms dispatch_memory
#print axioms combine_memory

end MoEMemory
