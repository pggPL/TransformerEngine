-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearQuantized

namespace NormLinearFP8
open NormLinearChecked NormLinear TELinear Joint

variable {m n k : ℕ} (u : Norm m k) {t : Tex n k} (ht : TexContracts t)
  (q : Quant m n k) (c : Batch) (a : Inputs m n k) (old cached : Mat n k)

include ht

set_option maxHeartbeats 2000000 in
theorem values_iff :
    step u t q c a old cached = reference u q c a old cached ↔ missing c = false := by
  constructor
  · intro h
    have hb := congrArg (fun r : Output m n k => r.bias) h
    simp only [step, reference, chose] at hb
    unfold missing
    grind
  · intro h
    unfold missing at h
    apply Output.ext
    all_goals
      simp only [step, reference, contribution, flags, NormLinear.norm, pull, chose,
        ht.tn, ht.nn, ht.nt, ht.reduce, ht.adds, LinearState.exactOps, Option.getD_some,
        Option.getD_none, add_zero] <;> grind

#print axioms values_iff

def micro (b : Batch) (first hit : Bool) : Batch :=
  { b with first := first, later := true, present := hit,
           fuse := true, dw := true, overwrite := false }

def run (u : Norm m k) (t : Tex n k) (q : Quant m n k) (c : Batch) :
    List (Inputs m n k) → Mat n k → Option (Mat n k) → List (Mat m n) × Mat n k × Option (Mat n k)
  | [], g, w => ([], g, w)
  | x :: xs, g, w =>
    let r := step u t q (micro c false w.isSome) x g (w.getD 0)
    let rest := run u t q c xs r.main r.workspace
    (r.y :: rest.1, rest.2)

def project (u : Norm m k) (q : Quant m n k) (c : Batch) (w : Mat n k) (x : Inputs m n k) :=
  forward (q.input (norm u (flags c) x).y) w x.b

theorem reuse (xs : List (Inputs m n k)) :
    run u t q c xs old (some cached) =
      (xs.map (project u q c cached), old + (xs.map (contribution u q c)).sum, some cached) := by
  induction xs generalizing old with
  | nil => simp [run]
  | cons x xs ih =>
    rw [run, (values_iff u ht q _ _ _ _).mpr (by simp [missing, micro])]
    simp [reference, micro, flags, NormLinear.norm, chose, contribution, project, ih, add_assoc]
    rfl

theorem refresh_and_accumulate (xs : List (Inputs m n k)) :
    let r := step u t q (micro c true c.present) a old cached
    let tail := run u t q c xs r.main r.workspace
    (r.y :: tail.1, tail.2) =
      ((a :: xs).map (project u q c (q.weight a.w)),
       ((a :: xs).map (contribution u q c)).sum, some (q.weight a.w)) := by
  rw [(values_iff u ht q _ _ _ _).mpr (by simp [missing, micro])]
  simp [reference, micro, flags, NormLinear.norm, chose, contribution, project, reuse u ht]
  rfl

#print axioms reuse
#print axioms refresh_and_accumulate
end NormLinearFP8
