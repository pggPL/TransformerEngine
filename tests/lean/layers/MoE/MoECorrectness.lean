-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import MoE
import ExtractedMoECorrectness
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul

noncomputable section
namespace MoE.Check

def expected (d : Dims) (train wide : Bool) : Result :=
  let source := [d.tokens,d.hidden]
  let routes := [d.tokens,d.topK]
  let expert := [d.slots,d.hidden]
  let counts := dense d "i64" [d.experts]
  let x := dense d "bf16" source
  let y := dense d "bf16" expert
  let state := State.mk (dense d "u8" [d.handle]) counts source routes expert
    "bf16" (if wide then "i64" else "i32") d.tokens d.tokens d.topK d.alignment
  let grads := [some x, none, some (dense d "fp32" routes), some y, none]
  ⟨d.tokens, [y, counts, dense d "fp32" [d.slots], x], if train then some state else none,
   if train then grads else []⟩

theorem metadata (d : Dims) (train wide : Bool) :
    realEP d train wide = expected d train wide ∧ fakeEP d train wide = realEP d train wide := by
  cases train <;> cases wide <;> exact ⟨rfl,rfl⟩

variable {m n k e : ℕ} {o : Ops m n k e}

def line (x dx : Vec m) (t : ℝ) : Vec m := fun i => x i + t * dx i

private theorem pair_path (g x dx : Vec m) :
    HasDerivAt (fun t => pair g (line x dx t)) (pair g dx) 0 := by
  unfold pair line
  refine HasDerivAt.fun_sum fun i _ => ?_
  exact HasDerivAt.const_mul _ (by simpa using
    (((hasDerivAt_id' (0 : ℝ)).mul_const (dx i)).const_add (x i)))

def loss (o : Ops m n k e) (r : Route m n k e) (u : Vec n) (v : Option (Vec n)) (g : Vec m)
    (x : Vec m) (w : Vec k) (y : Vec n) : ℝ :=
  let a := pyForward o r false x w y
  pair u a.x + pair (v.getD 0) a.w + pair g a.y

theorem derivative (h : Contract o exactConversions) (r : Route m n k e)
    (x dx : Vec m) (w dw : Vec k) (y dy u : Vec n) (v : Option (Vec n)) (g : Vec m) :
    let b := (pyTrain o r false false x w y u v g).2
    HasDerivAt (fun t => loss o r u v g (line x dx t) (line w dw t) (line y dy t))
      (pair b.x dx + pair b.w dw + pair b.y dy) 0 := by
  let b := (pyTrain o r false false x w y u v g).2
  have eq (a : Vec m) (c : Vec k) (d : Vec n) :
      loss o r u v g a c d = pair b.x a + pair b.w c + pair b.y d := by
    have H := routing_adjoint h r a c d u v g
    rw [training_correct h] at H
    unfold loss b
    rw [training_correct h, forward_correct h]
    exact H
  simp_rw [eq]
  exact ((pair_path b.x x dx).add (pair_path b.w w dw)).add (pair_path b.y y dy)

#print axioms metadata
#print axioms derivative

end MoE.Check
