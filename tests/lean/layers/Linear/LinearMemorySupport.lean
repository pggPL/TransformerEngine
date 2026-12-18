-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory

namespace ProjectionMemory
open LayerMemory

structure Flags where
  train : Bool
  fp8 : Bool
  dx : Bool
  dw : Bool
  bias : Bool
  trainB : Bool
  delay : Bool
  fuse : Bool
  rms : Bool
  returnNorm : Bool
  save : Bool

structure Events where
  norm : Bool
  mean : Bool
  returned : Bool
  quantAct : Bool
  separate : Bool
  quantWeight : Bool
  active : Bool
  savedInput : Bool
  savedAct : Bool
  savedWeight : Bool
  savedStats : Bool
  prepBias : Bool
  quantGrad : Bool
  rebuild : Bool
  dgrad : Bool
  wgrad : Bool
  intoMain : Bool
  gemmBias : Bool
  queued : Bool
  clearAct : Bool
  normBwd : Bool
  deliverX : Bool
  deliverB : Bool
  deriving DecidableEq

def expected (norm : Bool) (c : Flags) : Events :=
  let active := c.train && (norm || c.dx || c.dw || (c.bias && c.trainB))
  let ret := norm && c.returnNorm
  let dw := c.train && c.dw
  let early := active && c.bias && (c.fp8 || (!norm && !c.dw && c.trainB))
  let late := dw && c.bias && !c.fp8
  { norm, mean := norm && !c.rms, returned := ret
    quantAct := c.fp8, separate := c.fp8 && (!norm || ret), quantWeight := c.fp8
    active, savedInput := active && (norm || (dw && (!c.fp8 || c.save)))
    savedAct := if norm then active && (if ret then c.fp8 else dw) else dw && c.fp8 && !c.save
    savedWeight := active && c.fp8, savedStats := active && norm
    prepBias := early, quantGrad := active && c.fp8, rebuild := !norm && c.fp8 && dw && c.save
    dgrad := active && (norm || c.dx), wgrad := dw, intoMain := dw && c.fuse
    gemmBias := late, queued := dw && c.delay, clearAct := norm && dw && !ret && !c.delay
    normBwd := norm && active, deliverX := active && c.dx
    deliverB := c.trainB && (early || late) }

structure Size where
  rows : Nat
  inputs : Nat
  outputs : Nat
  other : Nat

def Size.x (s : Size) := 2 * s.rows * s.inputs
def Size.y (s : Size) := 2 * s.rows * s.outputs
def Size.w (s : Size) := 2 * s.outputs * s.inputs
def Size.b (s : Size) := 2 * s.outputs
def Size.qx (s : Size) := s.rows * s.inputs + 4
def Size.qy (s : Size) := s.rows * s.outputs + 4
def Size.qw (s : Size) := s.outputs * s.inputs + 4

structure Scratch where
  norm : Nat
  quantAct : Nat
  quantWeight : Nat
  forward : Nat
  preprocess : Nat
  rebuild : Nat
  dgrad : Nat
  wgrad : Nat
  normBwd : Nat

def cost (flag : Bool) (n : Nat) := if flag then n else 0

def params (s : Size) (e : Events) :=
  cost e.norm (2 * s.inputs) + cost e.mean (2 * s.inputs)

def baseline (s : Size) (c : Flags) (e : Events) :=
  s.other + s.x + s.w + cost c.bias s.b + params s e +
  cost (c.dw && c.fuse) (4 * s.outputs * s.inputs)

def statistics (s : Size) (e : Events) :=
  cost e.norm (4 * s.rows) + cost e.mean (4 * s.rows)

def activation (s : Size) (e : Events) :=
  if e.quantAct then s.qx else cost (e.norm && !e.returned) s.x

def publicBytes (s : Size) (e : Events) := s.y + cost e.returned s.x

def retained (s : Size) (e : Events) :=
  cost e.savedStats (statistics s e) + cost e.savedAct (activation s e) +
  cost e.savedWeight (cost e.quantWeight s.qw)

def forward (s : Size) (t : Scratch) (e : Events) : List Step :=
  let n := statistics s e
  let a := activation s e
  let w := cost e.quantWeight s.qw
  [⟨n + cost e.returned s.x + cost (!e.separate) a, cost e.norm t.norm, 0⟩,
   ⟨cost e.separate a, cost e.separate t.quantAct, 0⟩,
   ⟨w, cost e.quantWeight t.quantWeight, 0⟩,
   ⟨s.y, t.forward, cost (!e.savedStats) n + cost (!e.savedAct) a + cost (!e.savedWeight) w⟩]

def forwardExtra (s : Size) (t : Scratch) (e : Events) :=
  let a := activation s e
  let w := cost e.quantWeight s.qw
  statistics s e + cost e.returned s.x +
    max (cost (!e.separate) a + cost e.norm t.norm)
      (a + max (cost e.separate t.quantAct)
        (w + max (cost e.quantWeight t.quantWeight) (s.y + t.forward)))

private theorem splitCost (f : Bool) (n : Nat) : cost f n + cost (!f) n = n := by
  cases f <;> simp [cost]

private theorem join (b a t n : Nat) :
    max (b + a + t) (b + a + n) = b + (a + max t n) := by omega

private theorem last (b a t f : Nat) :
    max (b + a + t) (b + a - f) = b + (a + t) := by omega

theorem forward_correct (base : Nat) (s : Size) (t : Scratch) (e : Events) :
    valid base (forward s t e) ∧
    peak base (forward s t e) = base + forwardExtra s t e ∧
    endLive base (forward s t e) = base + publicBytes s e + retained s e := by
  have ha := splitCost e.separate (activation s e)
  have hn := splitCost e.savedStats (statistics s e)
  have hx := splitCost e.savedAct (activation s e)
  have hw := splitCost e.savedWeight (cost e.quantWeight s.qw)
  refine ⟨?_, ?_, ?_⟩
  · simp only [forward, valid, and_true]
    omega
  · simp only [forward, peak, forwardExtra, Nat.sub_zero]
    rw [last, join, join]
    omega
  · simp only [forward, endLive, publicBytes, retained]
    omega

def incoming (s : Size) (e : Events) :=
  cost e.active s.y + cost e.normBwd (cost e.returned s.x)

def prep (s : Size) (e : Events) := cost e.quantGrad s.qy + cost e.prepBias s.b

def replay (s : Size) (e : Events) := cost e.rebuild s.qx

def dgemm (s : Size) (e : Events) := cost e.dgrad s.x

def weightResult (s : Size) (e : Events) := cost (e.wgrad && !e.intoMain) s.w

def write (s : Size) (e : Events) := weightResult s e + cost e.gemmBias s.b

def normTemp (s : Size) (e : Events) :=
  cost e.normBwd (cost e.returned s.x + s.x)

def normGrads (s : Size) (e : Events) := cost e.normBwd (params s e)

def immediateBias (s : Size) (e : Events) :=
  cost e.prepBias s.b + cost (!e.queued) (cost e.gemmBias s.b)

def gradients (s : Size) (e : Events) :=
  cost e.deliverX (dgemm s e) + normGrads s e + weightResult s e +
  cost e.deliverB (cost e.prepBias s.b + cost e.gemmBias s.b)

def immediate (s : Size) (e : Events) :=
  cost e.deliverX (dgemm s e) + normGrads s e + cost (!e.queued) (weightResult s e) +
  cost e.deliverB (immediateBias s e)

def pending (s : Size) (e : Events) :=
  cost e.queued (cost e.savedAct (activation s e) + replay s e +
    if e.quantGrad then s.qy else cost e.active s.y)

-- Float8TensorStorage.clear releases the data, keeping scale_inv.
def cleared (s : Size) (e : Events) :=
  cost (!e.queued) (cost e.clearAct (cost e.savedAct (activation s e) - cost e.quantAct 4))

def operands (s : Size) (e : Events) :=
  retained s e + incoming s e + cost e.quantGrad s.qy + replay s e

def release (s : Size) (e : Events) :=
  (operands s e - cleared s e - pending s e) + normTemp s e +
  cost (!e.deliverX) (dgemm s e) + cost (!e.deliverB) (immediateBias s e)

def backward (s : Size) (t : Scratch) (e : Events) : List Step :=
  [⟨prep s e, cost (e.quantGrad || e.prepBias) t.preprocess, 0⟩,
   ⟨replay s e, cost e.rebuild t.rebuild, 0⟩,
   ⟨dgemm s e, cost e.dgrad t.dgrad, 0⟩,
   ⟨cost (!e.queued) (write s e), cost (e.wgrad && !e.queued) t.wgrad, cleared s e⟩,
   ⟨normTemp s e + normGrads s e, cost e.normBwd t.normBwd, release s e⟩]

def backwardExtra (s : Size) (t : Scratch) (e : Events) :=
  let finish := normTemp s e + normGrads s e + cost e.normBwd t.normBwd
  let dw := cost (!e.queued) (write s e) +
    max (cost (e.wgrad && !e.queued) t.wgrad) (finish - cleared s e)
  let dx := dgemm s e + max (cost e.dgrad t.dgrad) dw
  let input := replay s e + max (cost e.rebuild t.rebuild) dx
  prep s e + max (cost (e.quantGrad || e.prepBias) t.preprocess) input

def flush (s : Size) (t : Scratch) (e : Events) : List Step :=
  [⟨cost e.queued (write s e), cost e.queued t.wgrad,
    pending s e + cost (!e.deliverB) (cost e.queued (cost e.gemmBias s.b))⟩]

def flushExtra (s : Size) (t : Scratch) (e : Events) :=
  cost e.queued (write s e + t.wgrad)

private theorem storage (s : Size) (e : Events) :
    cleared s e + pending s e ≤ operands s e := by
  have hc := splitCost e.clearAct (cost e.savedAct (activation s e) - cost e.quantAct 4)
  simp only [cleared, pending, operands, retained, incoming]
  cases h : e.queued <;> cases g : e.quantGrad <;> simp only [cost, Bool.not_true, Bool.not_false,
    Bool.false_eq_true, ↓reduceIte] at * <;> omega

private theorem splitWrite (s : Size) (e : Events) :
    cost (!e.queued) (write s e) =
      cost (!e.queued) (weightResult s e) + cost (!e.queued) (cost e.gemmBias s.b) := by
  cases h : e.queued <;> simp [cost, write]

private theorem finish (b a t f n p r : Nat) (h : f ≤ b + a) :
    max (b + a + t) (max (b + a - f + n + p) (b + a - f + n - r)) =
      b + (a + max t (n + p - f)) := by omega

theorem backward_correct (root : Nat) (s : Size) (t : Scratch) (e : Events) :
    let start := root + retained s e + incoming s e
    valid start (backward s t e) ∧
    peak start (backward s t e) = start + backwardExtra s t e ∧
    endLive start (backward s t e) = root + immediate s e + pending s e := by
  have hs := storage s e
  have hx := splitCost e.deliverX (dgemm s e)
  have hb := splitCost e.deliverB (immediateBias s e)
  have hw := splitWrite s e
  have h : immediateBias s e = cost e.prepBias s.b + cost (!e.queued) (cost e.gemmBias s.b) := rfl
  have h₁ : prep s e = cost e.quantGrad s.qy + cost e.prepBias s.b := rfl
  have h₂ : operands s e = retained s e + incoming s e + cost e.quantGrad s.qy + replay s e := rfl
  refine ⟨?_, ?_, ?_⟩
  · simp only [backward, valid, release, and_true]
    omega
  · simp only [backward, backwardExtra, peak, Nat.sub_zero]
    rw [finish _ _ _ _ _ _ _ (by omega), join, join, join]
  · simp only [backward, endLive, release, immediate]
    omega

theorem flush_correct (root : Nat) (s : Size) (t : Scratch) (e : Events) :
    let start := root + immediate s e + pending s e
    valid start (flush s t e) ∧
    peak start (flush s t e) = start + flushExtra s t e ∧
    endLive start (flush s t e) = root + gradients s e := by
  simp only [flush, valid, peak, endLive, flushExtra, immediate, immediateBias, gradients, write]
  cases h : e.queued <;> cases b : e.deliverB <;>
    simp [cost] <;> omega

def schedule (s : Size) (t : Scratch) (e : Events) :=
  forward s t e ++ ⟨incoming s e, 0, 0⟩ :: (backward s t e ++ flush s t e)

def Budget (s : Size) (t : Scratch) (c : Flags) (run ref : Events) : Prop :=
  let base := baseline s c ref
  let root := base + publicBytes s ref
  let start := root + retained s ref + incoming s ref
  let queued := root + immediate s ref + pending s ref
  let f := base + forwardExtra s t ref
  let b := start + backwardExtra s t ref
  let d := queued + flushExtra s t ref
  valid base (schedule s t run) ∧
  peak base (forward s t run) = f ∧
  endLive base (forward s t run) = root + retained s ref ∧
  peak start (backward s t run) = b ∧
  endLive start (backward s t run) = queued ∧
  peak queued (flush s t run) = d ∧
  peak base (schedule s t run) = max f (max b d) ∧
  endLive base (schedule s t run) = root + gradients s ref

theorem budget (s : Size) (t : Scratch) (c : Flags) (e : Events) : Budget s t c e e := by
  let base := baseline s c e
  let root := base + publicBytes s e
  obtain ⟨fv, fp, fe⟩ := forward_correct base s t e
  obtain ⟨bv, bp, be⟩ := backward_correct root s t e
  obtain ⟨dv, dp, de⟩ := flush_correct root s t e
  refine ⟨?_, fp, fe, bp, be, dp, ?_, ?_⟩
  · rw [schedule, valid_append]
    refine ⟨fv, ?_⟩
    rw [fe, valid, Nat.sub_zero, valid_append, be]
    exact ⟨Nat.zero_le _, bv, dv⟩
  · rw [schedule, training_peak, fp, fe, peak_append, bp, be, dp]
  · rw [schedule, endLive_append, fe, endLive, Nat.sub_zero, endLive_append, be, de]

#print axioms forward_correct
#print axioms backward_correct
#print axioms flush_correct
#print axioms budget
end ProjectionMemory
