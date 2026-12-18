-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDPAMemory

namespace DPAMemory
open LayerMemory

def maskPeak (m : Memory) (n : Nat) :=
  max (max (n + 8 * m.batch + m.reduceTemp) (16 * m.batch + m.scanTemp))
    (max (20 * m.batch) (16 * m.batch + 8))

theorem from_mask (m : Memory) (n live : Nat) :
    valid live (fromMask m n) ∧
    peak live (fromMask m n) = live + maskPeak m n ∧
    endLive live (fromMask m n) = live + m.offsets := by
  simp [fromMask, peak, endLive, valid, maskPeak, Memory.offsets]
  omega

def mode (c : Config) : Lengths :=
  if c.thd then .supplied
  else if c.padding then (if c.cross then .twoMasks else .sharedMask)
  else if c.cross then .twoKeys else .sameKey

def replays (c : Config) (b : Backend) := c.checkpoint && b != .flash

theorem routing (c : Config) (b : Backend) :
    dispatch c b = ⟨b, replays c b, mode c⟩ := by
  cases b <;> simp [dispatch, replays, mode] <;> grind

def prepare (m : Memory) (warm : Bool) : Lengths → List Step
  | .supplied => []
  | .sameKey => cached m warm false
  | .twoKeys => cached m warm true
  | .sharedMask => fromMask m m.maskQ ++ fromMask m m.maskQ
  | .twoMasks => fromMask m m.maskQ ++ fromMask m m.maskKV

def computed (m : Memory) : Lengths → Nat
  | .sharedMask | .twoMasks => 2 * m.offsets
  | _ => 0

def newCache (m : Memory) (c : Config) :=
  if c.thd || c.padding || c.warm then 0 else
    if c.cross then 2 * m.offsets else m.offsets

def localOffsets (m : Memory) (c : Config) :=
  if c.padding && !c.thd then 2 * m.offsets else 0

def setupPeak (m : Memory) (c : Config) :=
  if c.padding && !c.thd then
    max (maskPeak m m.maskQ)
        (m.offsets + maskPeak m (if c.cross then m.maskKV else m.maskQ))
  else newCache m c

theorem setup (m : Memory) (c : Config) (live : Nat) :
    let xs := prepare m c.warm (mode c)
    valid live xs ∧ peak live xs = live + setupPeak m c ∧
    endLive live xs = live + newCache m c + localOffsets m c ∧
    computed m (mode c) = localOffsets m c := by
  have hm (n x : Nat) := from_mask m n x
  cases thd : c.thd <;> cases pad : c.padding <;> cases cross : c.cross <;>
    simp [prepare, mode, setupPeak, newCache, localOffsets, computed, thd, pad, cross,
      valid_append, peak_append, endLive_append, (hm _ _).1, (hm _ _).2.1, (hm _ _).2.2,
      valid, peak, endLive, cached] <;>
    cases w : c.warm <;> (try simp [valid, peak, endLive]) <;> omega

def forwardSteps (m : Memory) (k : Kernel) (replay : Bool) (z : Nat) : List Step :=
  if replay then [⟨k.checkpointState, 0, 0⟩, ⟨m.output, k.noGradTemp, 0⟩]
  else [⟨m.output + k.saved, k.forwardTemp, if k.retainsLengths then 0 else z⟩]

def backwardSteps (m : Memory) (k : Kernel) (replay : Bool) (z : Nat) : List Step :=
  if replay then
    [⟨m.output + k.saved, k.forwardTemp, 0⟩,
     ⟨m.qkv, k.backwardTemp, m.output + k.saved + k.checkpointState + z⟩]
  else [⟨m.qkv, k.backwardTemp, k.saved + if k.retainsLengths then z else 0⟩]

def retained (k : Kernel) (replay : Bool) (z : Nat) :=
  if replay then z + k.checkpointState
  else k.saved + if k.retainsLengths then z else 0

def forwardExtra (m : Memory) (k : Kernel) (replay : Bool) :=
  m.output + if replay then k.checkpointState + k.noGradTemp else k.saved + k.forwardTemp

def backwardExtra (m : Memory) (k : Kernel) (replay : Bool) :=
  let grad := m.qkv + k.backwardTemp
  if replay then m.output + k.saved + max k.forwardTemp grad else grad

theorem kernel_peaks (m : Memory) (k : Kernel) (replay : Bool) (base z : Nat) :
    let f := forwardSteps m k replay z
    let b := backwardSteps m k replay z
    let x := base + z
    let g := base + m.output + retained k replay z + m.output
    valid x f ∧ peak x f = x + forwardExtra m k replay ∧
    endLive x f = base + m.output + retained k replay z ∧
    valid g b ∧ peak g b = g + backwardExtra m k replay ∧
    endLive g b = base + 2 * m.output + m.qkv := by
  cases replay <;> cases keep : k.retainsLengths <;>
    simp [forwardSteps, backwardSteps, forwardExtra, backwardExtra, retained, keep,
      valid, peak, endLive] <;> omega

def forward (m : Memory) (c : Config) (cost : Backend → Kernel) (b : Backend) :=
  let r := dispatch c b
  prepare m c.warm r.lengths ++ forwardSteps m (cost r.backend) r.replay (computed m r.lengths)

def backward (m : Memory) (c : Config) (cost : Backend → Kernel) (b : Backend) :=
  let r := dispatch c b
  backwardSteps m (cost r.backend) r.replay (computed m r.lengths)

def entry (m : Memory) := m.ambient + m.qkv

def forwardDelta (m : Memory) (c : Config) (cost : Backend → Kernel) (b : Backend) :=
  max (setupPeak m c) (newCache m c + localOffsets m c + forwardExtra m (cost b) (replays c b))

def backwardEntry (m : Memory) (c : Config) (cost : Backend → Kernel) (b : Backend) :=
  entry m + newCache m c + m.output +
    retained (cost b) (replays c b) (localOffsets m c) + m.output

theorem peaks (m : Memory) (c : Config) (cost : Backend → Kernel) (b : Backend) :
    let f := forward m c cost b
    let d := backward m c cost b
    let g := endLive (entry m) f + m.output
    valid (entry m) f ∧ valid g d ∧
    peak (entry m) f = entry m + forwardDelta m c cost b ∧
    g = backwardEntry m c cost b ∧
    peak g d = backwardEntry m c cost b + backwardExtra m (cost b) (replays c b) ∧
    endLive g d = entry m + newCache m c + 2 * m.output + m.qkv := by
  obtain ⟨v, p, e, bytes⟩ := setup m c (entry m)
  obtain ⟨vf, pf, ef, vb, pb, eb⟩ :=
    kernel_peaks m (cost b) (replays c b) (entry m + newCache m c) (localOffsets m c)
  simp only [forward, backward, routing, bytes, valid_append, peak_append, endLive_append,
    v, p, e, vf, pf, ef, vb, pb, eb, backwardEntry, forwardDelta, true_and, and_true]
  omega

theorem training_bound (m : Memory) (c : Config) (cost : Backend → Kernel) (b : Backend)
    {live dy : Nat} {f d : List Step} (hx : live ≤ entry m) (hg : dy ≤ m.output)
    (hf : covers (forward m c cost b) f) (hd : covers (backward m c cost b) d) :
    peak live (f ++ ⟨dy, 0, 0⟩ :: d) ≤
      max (entry m + forwardDelta m c cost b)
          (backwardEntry m c cost b + backwardExtra m (cost b) (replays c b)) := by
  obtain ⟨_, _, pf, _, pd, _⟩ := peaks m c cost b
  have bound := training_peak_bound hx hg hf hd
  rw [pf, pd] at bound
  exact bound

#print axioms from_mask
#print axioms routing
#print axioms setup
#print axioms kernel_peaks
#print axioms peaks
#print axioms training_bound

end DPAMemory
