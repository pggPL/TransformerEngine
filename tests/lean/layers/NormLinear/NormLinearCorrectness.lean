-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearCorrectness

namespace NormLinearChecked
open NormLinear TELinear Joint NormMeta LinearState

theorem admission (c : Admission) : accepted c = supported c := by
  unfold accepted supported
  grind

set_option maxHeartbeats 1500000 in
theorem slots (c : Profile) (d : Dims) :
    impl c d = metadata c d (if c.w32 then "fp32" else "bf16") := by
  cases h : c.train <;> cases w : c.w32 <;>
    simp [impl, metadata, h, w, bf, fp, List.replicate_succ] <;> grind

set_option maxHeartbeats 1500000 in
theorem fake_slots (c : Profile) (d : Dims) : fake c d = metadata c d "bf16" := by
  cases h : c.train <;> cases w : c.w32 <;>
    simp [fake, metadata, h, w, bf, fp, List.replicate_succ] <;> grind

theorem parity_iff (c : Profile) (d : Dims) :
    agree (impl c d) (fake c d) ↔ mismatch c = false := by
  rw [agree, slots, fake_slots]
  cases h : c.w32
  · simp [mismatch, h]
  cases q : c.fp8
  · simp [mismatch, metadata, q]
  cases a : c.cache <;> cases p : c.present <;> cases f : c.first <;> cases t : c.train <;>
    simp [metadata, mismatch, fp, quantized, h, q, a, p, f, t]

theorem flat (c : Profile) (d : Dims) :
    (impl c d).flatMap payload = (fake c d).flatMap payload := by
  rw [slots, fake_slots]
  cases q : c.fp8 <;> cases a : c.cache <;> cases p : c.present <;>
    cases f : c.first <;> cases t : c.train <;>
    simp [metadata, fp, payload, quantized, q, a, p, f, t]

theorem cache_miss (c : Profile) (d : Dims)
    (w : c.w32 = true) (q : c.fp8 = true) (a : c.cache = true) (p : c.present = false) :
    ¬ agree (impl c d) (fake c d) := by
  simp [parity_iff, mismatch, w, q, a, p]

variable {m n k : ℕ} {u : Norm m k} {t : Tex n k}

set_option maxHeartbeats 1800000 in
theorem train (ht : TexContracts t) (hu : FusedContract u) (q : Quant m n k)
    (c : Train) (a : Inputs m n k) (old : Mat n k) (h : fault c = false) :
    implTraining u t q c a old = training u q c a old := by
  unfold fault missingBias at h
  unfold FusedContract at hu
  apply Trace.ext <;> try apply Result.ext
  all_goals
    simp only [implTraining, training, NormLinear.norm, pull, chose, hu, ht.tn, ht.nn, ht.nt, ht.reduce,
      ht.adds, exactOps, Option.getD_some, Option.getD_none, add_zero] <;> grind

#print axioms admission
#print axioms parity_iff
#print axioms fake_slots
#print axioms cache_miss
#print axioms flat
#print axioms slots
#print axioms train

theorem train_iff (ht : TexContracts t) (hu : FusedContract u) (q : Quant m n k)
    (c : Train) (a : Inputs m n k) (old : Mat n k) :
    implTraining u t q c a old = training u q c a old ↔ fault c = false := by
  refine ⟨fun h => ?_, train ht hu q c a old⟩
  have hb := congrArg (fun r : Trace m n k => r.bias) h
  simp only [implTraining, training, chose] at hb
  unfold fault missingBias
  grind

def recover (c : Train) (old : Mat n k) (r : Trace m n k) : Result m n k :=
  { r.toResult with
    bias := merge r.bias r.lateB
    dw := if r.marked then some (if c.first || c.overwrite then r.main else r.main - old)
          else merge r.dw r.lateW }

theorem recovered (ht : TexContracts t) (hu : FusedContract u) (q : Quant m n k)
    (c : Train) (a : Inputs m n k) (old : Mat n k)
    (plain : c.fp8 = false) (ok : fault c = false) :
    recover c old (implTraining u t q c a old) = extracted u t c.toFlags a := by
  rw [train ht hu q c a old ok, values_correct ht hu _ _ (by simpa [fault, plain] using ok)]
  apply Result.ext <;>
    simp [recover, training, reference, plain, chose] <;> split_ifs <;>
      simp (config := { failIfUnchanged := false }) [merge] <;> grind

theorem derivative (ht : TexContracts t) (hu : FusedContract u) (q : Quant m n k)
    (c : Train) (a : Inputs m n k) (old : Mat n k) (v : Direction m n k)
    (hn : NormContract u c.toFlags a v) (plain : c.fp8 = false) (ok : fault c = false)
    (hx : c.dx = false → v.x = 0) (hw : c.dw = false → v.w = 0)
    (hb : c.trainB = false → v.b = 0) :
    HasDerivAt (fun r => loss a (recover c old (implTraining u t q c (shift a v r) old)))
      ((recover c old (implTraining u t q c a old)).dot v) 0 := by
  simp only [fun i => recovered ht hu q c i old plain ok]
  exact NormLinear.derivative ht hu c.toFlags a v hn (by simpa [fault, plain] using ok) hx hw hb

abbrev State (n k : ℕ) := Pending (Mat n k) (Vec n)

def enqueue (run : Mat n k → Trace m n k) (s : State n k) : State n k :=
  let event := run s.grads.w.main
  let write (w : Buffers (Mat n k)) : Buffers (Mat n k) :=
    let result := run w.main
    ⟨result.main, merge w.grad (merge result.dw result.lateW)⟩
  submit s event.bias ⟨write, event.lateB⟩ event.queued

def update (u : Norm m k) (q : Quant m n k) (c : Train) (a : Inputs m n k)
    (s : Grads (Mat n k) (Vec n)) : Grads (Mat n k) (Vec n) :=
  let z := (norm u c.toFlags a).y
  let step := if c.fp8 then dW (q.grad a.g) (q.input z) else dW a.g z
  let main := if c.dw && c.fuse then
                if c.first || c.overwrite then step else s.w.main + step
              else s.w.main
  ⟨⟨main, merge s.w.grad (chose (c.dw && !c.fuse) step)⟩,
    merge s.b (chose (c.bias && c.trainB) (if c.returnB then a.gb else db a.g))⟩

theorem fifo (ht : TexContracts t) (hu : FusedContract u) (q : Quant m n k)
    (c : Train) (a : Inputs m n k) (s : State n k) (ok : fault c = false)
    (order : (c.delay && c.dw) = false → s.fifo = []) :
    drain (enqueue (implTraining u t q c a) s) = update u q c a (drain s) := by
  have runs : implTraining u t q c a = training u q c a := funext fun old =>
    train ht hu q c a old ok
  rw [runs]
  unfold enqueue
  dsimp only
  rw [submit_correct _ _ _ (training u q c a s.grads.w.main).queued
      (fun h => Or.inl (order h))]
  simp only [training, update, chose]
  congr 1
  · congr 1
    · split_ifs <;> grind
    · congr 1
      split_ifs <;> simp (config := { failIfUnchanged := false }) [merge] <;> grind
  · congr 1
    split_ifs <;> simp (config := { failIfUnchanged := false }) [merge] <;> grind

#print axioms train_iff
#print axioms recovered
#print axioms derivative
#print axioms fifo

end NormLinearChecked
