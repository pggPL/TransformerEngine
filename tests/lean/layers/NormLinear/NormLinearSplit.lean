-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormLinearSplit

namespace NormLinearSplit
open TELinear NormLinear NormLinearChecked Joint

variable {m : ℕ} (u : Norm m 16) {t : Tex 16 16} (q : Quant m 16 16)
  (c : Request) (a : Inputs m 16 16) (old l r : Matrix16)

def missing (c : Request) := c.split && c.fuse && (c.left || c.right)

def delta : Matrix16 :=
  let z := if c.norm then (u.fwd false false a.eps a.x a.gamma (some a.beta)).y else a.x
  if c.fp8 then dW (q.grad a.g) (q.input z) else dW a.g z

def leaf (train prior : Bool) (before grad : Matrix16) : Option Matrix16 :=
  if train then some (if prior then before + grad else grad)
  else if prior then some before else none

def reference : Outcome :=
  let dw := delta u q c a
  { shared := !(c.split && c.copied)
    missing := false
    left := leaf (c.left && !c.fuse) c.prior l (if c.split then cut 0 7 dw else dw)
    right := if c.split then leaf (c.right && !c.fuse) c.prior r (cut 7 16 dw) else none
    main := if c.left && c.fuse then (if c.first then dw else old + dw) else old
    queued := c.delay && (c.left || (c.split && c.right)) }

theorem lookup (t : Tex 16 16) :
    (actual u t q c a old l r).missing = missing c := by
  simp only [actual, missing]
  grind

set_option maxHeartbeats 1500000 in
theorem correct_iff (ht : TexContracts t) :
    actual u t q c a old l r = reference u q c a old l r ↔ missing c = false := by
  constructor
  · intro h
    rw [← lookup u q c a old l r t, h]
    rfl
  · intro h
    unfold missing at h
    apply Outcome.ext
    all_goals
      simp only [actual, reference, leaf, delta, ht.nt, ht.adds, LinearState.exactOps]
      grind

theorem partition (v : Matrix16) : cut 0 7 v + cut 7 16 v = v := by
  funext i
  simp [cut]
  split_ifs <;> simp_all
  omega

theorem counterexample (norm delay : Bool) (t : Tex 16 16) :
    let bad : Request := ⟨norm,false,true,false,true,true,true,delay,false,false⟩
    (actual u t q bad a old l r).shared = true ∧
    (actual u t q bad a old l r).missing = true := by
  exact ⟨rfl,rfl⟩

#print axioms lookup
#print axioms correct_iff
#print axioms partition
#print axioms counterexample

end NormLinearSplit
