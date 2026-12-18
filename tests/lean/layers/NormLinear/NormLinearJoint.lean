-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearJoint
import NormRounding

namespace NormLinearJoint
open NormLinearPublic NormLinearChecked NormLinear NormMeta Joint TELinear

variable {m n k : ℕ} {u : Norm m k} {t : Tex n k}

theorem runs (c : Request) : ValidConfig (config c) ∧ PythonAccepts (config c) := by
  have ok : ValidConfig (config c) := by
    cases h : c.fp8 <;> simp [ValidConfig, config, plan, localConfig, Constructible, h]
  exact ⟨ok, ((valid_iff_python _).mp ok).2⟩

theorem dispatches (c : Request) :
    custom c = (dispatch (route c)).custom ∧ custom c = (c.compile && !c.fuse && !c.delay) := by
  rw [dispatch_correct]
  simp [route, target, supported, custom]
  grind

set_option maxHeartbeats 1500000 in
theorem layout (c : Request) (d : Dims) : actual c d = boundary c d := by
  cases f : c.fuse <;> cases l : c.delay <;> cases h : c.fp8 <;>
    simp [boundary, actual, shape, metadata, f, l, h, bf, fp] <;> grind

theorem custom_layout (c : Request) (d : Dims) (h : custom c = true) :
    actual c d = impl (shape c) d ∧ agree (actual c d) (fake (shape c) d) := by
  rw [(dispatches c).2] at h
  simp at h
  rw [layout, agree, slots, fake_slots]
  simp [boundary, shape, h.1.2, h.2]

set_option maxHeartbeats 1500000 in
theorem same_values (q : Quant m n k) (c : Request) (a : Inputs m n k) (old : Mat n k) :
    step u t q c a old = constructed u t q (plan c) a old := by
  apply Trace.ext <;> try apply Result.ext
  all_goals simp [step, constructed, plan] <;> grind

theorem skipped_fault (c : Request) : skipped c = fault (plan c) := by
  simp [skipped, fault, missingBias, plan]
  grind

structure Certified (u : Norm m k) (t : Tex n k) (q : Quant m n k) (c : Request)
    (a : Inputs m n k) (old : Mat n k) : Prop where
  valid : ValidConfig (config c)
  accepted : PythonAccepts (config c)
  selected : custom c = (dispatch (route c)).custom
  slots : actual c ⟨m,k,n⟩ = boundary c ⟨m,k,n⟩
  parity : custom c = true → agree (actual c ⟨m,k,n⟩) (fake (shape c) ⟨m,k,n⟩)
  values : step u t q c a old = training u q (plan c) a old
  update : ∀ s : State n k, ((c.delay && c.dw) = false → s.fifo = []) →
    drain (enqueue (step u t q c a) s) = NormLinearChecked.update u q (plan c) a (drain s)
  derivative : ∀ v : Direction m n k, NormContract u (plan c).toFlags a v → c.fp8 = false →
    (c.dx = false → v.x = 0) → (c.dw = false → v.w = 0) → (c.trainB = false → v.b = 0) →
    HasDerivAt (fun r => loss a (recover (plan c) old (step u t q c (shift a v r) old)))
      ((recover (plan c) old (step u t q c a old)).dot v) 0

theorem certified_iff (ht : TexContracts t) (hu : FusedContract u) (q : Quant m n k)
    (c : Request) (a : Inputs m n k) (old : Mat n k) :
    Certified u t q c a old ↔ skipped c = false := by
  rw [skipped_fault]
  have equal : ∀ i g, step u t q c i g = implTraining u t q (plan c) i g :=
    fun i g => same_values q c i g
  constructor
  · intro h
    exact (train_iff ht hu q (plan c) a old).mp ((equal a old).symm.trans h.values)
  · intro ok
    refine ⟨(runs c).1, (runs c).2, (dispatches c).1, layout _ _,
      fun h => (custom_layout _ _ h).2, (equal a old).trans (train ht hu q _ _ _ ok), ?_, ?_⟩
    · intro s order
      rw [funext (equal a)]
      exact fifo ht hu q _ _ _ ok order
    · intro v hn plain hx hw hb
      simp only [equal]
      exact NormLinearChecked.derivative ht hu q _ _ _ _ hn plain ok hx hw hb

theorem witnesses (ht : TexContracts t) (hu : FusedContract u) (q : Quant m n k)
    (a : Inputs m n k) (old : Mat n k) :
    (∃ c, custom c = true ∧ c.fp8 = false ∧ Certified u t q c a old) ∧
    (∃ c, custom c = false ∧ c.fp8 = true ∧ c.delay = true ∧ c.fuse = true ∧
      Certified u t q c a old) ∧
    (∃ c, PythonAccepts (config c) ∧ custom c = true ∧ ¬ Certified u t q c a old) := by
  refine ⟨⟨{}, rfl, rfl, (certified_iff ht hu _ _ _ _).mpr rfl⟩,
    ⟨{fp8 := true, delay := true, fuse := true}, rfl, rfl, rfl, rfl,
      (certified_iff ht hu _ _ _ _).mpr rfl⟩, ⟨{dw := false}, (runs _).2, rfl, ?_⟩⟩
  rw [certified_iff ht hu]
  decide

def operand (u : Norm m k) (q : Quant m n k) (c : Request) (a : Inputs m n k) :=
  let z := (NormLinear.norm u (plan c).toFlags a).y
  if c.fp8 then q.input z else z

def upstream (q : Quant m n k) (c : Request) (a : Inputs m n k) :=
  if c.fp8 then q.grad a.g else a.g

def micro (c : Request) (reset : Bool) :=
  { c with first := reset, later := !reset, overwrite := false, dw := true, fuse := true }

def push (u : Norm m k) (t : Tex n k) (q : Quant m n k) (c : Request)
    (reset : Bool) (s : State n k) (a : Inputs m n k) :=
  enqueue (step u t q (micro c reset) a) s

private def write (u : Norm m k) (t : Tex n k) (q : Quant m n k) (c : Request)
    (reset : Bool) (old : Mat n k) (a : Inputs m n k) :=
  (step u t q (micro c reset) a old).main

private theorem project (q : Quant m n k) (c : Request)
    (reset : Bool) (s : State n k) (order : c.delay = false → s.fifo = []) (a : Inputs m n k) :
    (drain (push u t q c reset s a)).w.main = write u t q c reset (drain s).w.main a ∧
    (c.delay = false → (push u t q c reset s a).fifo = []) := by
  have queued : (step u t q (micro c reset) a s.grads.w.main).queued = c.delay := by
    cases h : c.delay <;> simp [step, micro, h]
  unfold push enqueue
  dsimp only
  rw [queued, submit_correct _ _ _ c.delay (fun h => Or.inl (order h))]
  exact ⟨rfl, fun h => by simp [submit, h, order h]⟩

private theorem many (q : Quant m n k) (c : Request)
    (s : State n k) (order : c.delay = false → s.fifo = []) (xs : List (Inputs m n k)) :
    (drain (xs.foldl (push u t q c false) s)).w.main =
      xs.foldl (write u t q c false) (drain s).w.main := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih =>
    have h := project (u := u) (t := t) q c false s order a
    rw [List.foldl_cons, List.foldl_cons, ih _ h.2, h.1]

theorem main_grad_error (u : Norm m k) (t : Tex n k) (q : Quant m n k) (c : Request)
    (s : State n k) (order : c.delay = false → s.fifo = [])
    (i : Fin n) (j : Fin k) (first : Inputs m n k) (xs : List (Inputs m n k))
    (err : Joint.Request n k → ℝ)
    (base : |t.nt (operand u q c first) (upstream q c first) i j -
        dW (upstream q c first) (operand u q c first) i j| ≤
      err (NormRounding.pack true (operand u q c first) (upstream q c first)))
    (steps : Within i j t err (t.nt (operand u q c first) (upstream q c first))
      (xs.map (fun a => NormRounding.pack false (operand u q c a) (upstream q c a)))) :
    |(drain (xs.foldl (push u t q c false) (push u t q c true s first))).w.main i j -
      ((first :: xs).map (fun a => dW (upstream q c a) (operand u q c a))).sum i j| ≤
      err (NormRounding.pack true (operand u q c first) (upstream q c first)) +
      (xs.map (fun a => err (NormRounding.pack false (operand u q c a) (upstream q c a)))).sum := by
  have h := project (u := u) (t := t) q c true s order first
  rw [many q c _ h.2, h.1]
  refine NormRounding.error t (operand u q c) (upstream q c) (write u t q c) ?_ ?_
    i j _ first xs err base steps
  all_goals
    intro old a
    cases f : c.fp8 <;> cases r : c.rms <;>
      simp [write, micro, step, operand, upstream, NormLinear.norm, plan, chose, f, r]

#print axioms main_grad_error

#print axioms runs
#print axioms dispatches
#print axioms layout
#print axioms custom_layout
#print axioms same_values
#print axioms certified_iff
#print axioms witnesses

end NormLinearJoint
