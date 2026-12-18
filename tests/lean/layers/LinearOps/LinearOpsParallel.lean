-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedLinearOpsParallel

namespace LinearOpsDist
open TELinear Joint ParallelLinear

variable {l m n k : ℕ} {t : Tex n k}

set_option maxHeartbeats 1500000 in
theorem distributed (h : TexContracts t) (net : Network l m n k) (q : Quant n k)
    (d : Mode) (r : Route) (p : Precision) (a : Data d l m n k) :
    extracted t net q d r p a = reference net q d r p a := by
  cases d <;> cases r <;> cases p <;>
    simp [extracted, reference, localY, localX, fullX, fullG, h.tn, h.nn, h.nt, h.reduce]

structure Direction (d : Mode) (l m n k : ℕ) where
  x : Mat (xRows d l m) k
  w : Mat n k
  b : Vec n

variable {d : Mode}

def shift (a : Data d l m n k) (v : Direction d l m n k) (s : ℝ) :=
  {a with x := fun i j => a.x i j + s * v.x i j
          w := fun i j => a.w i j + s * v.w i j
          b := fun i => a.b i + s * v.b i}

def partialY (net : Network l m n k) (r : Route) (a : Data d l m n k) :=
  forward (fullX net d a.x) a.w (if r == .biased then a.b else 0)

def pairing (o : Result d l m n k) (v : Direction d l m n k) :=
  pair o.dx v.x + pair o.dw v.w + ∑ j, o.bias.getD 0 j * v.b j

theorem derivative {p : ℕ} (h : TexContracts t) (r : Route) (q : Quant n k)
    (net : ℝ → Fin p → Network l m n k) (a : Fin p → Data d l m n k)
    (v : Fin p → Direction d l m n k) (u : Fin p → Mat m k)
    (readout : (Fin p → Mat (yRows d l m) n) → ℝ)
    (gather : ∀ s i, fullX (net s i) d (shift (a i) (v i) s).x =
      fun z j => fullX (net 0 i) d (a i).x z j + s * u i z j)
    (outputAdjoint : ∀ s,
      readout (fun i => localY (net s i) d (partialY (net s i) r (shift (a i) (v i) s))) =
        ∑ i, pair (fullG (net 0 i) d (a i).g) (partialY (net s i) r (shift (a i) (v i) s)))
    (inputAdjoint :
      (∑ i, pair (localX (net 0 i) d (dX (fullG (net 0 i) d (a i).g) (a i).w)) (v i).x) =
        ∑ i, pair (dX (fullG (net 0 i) d (a i).g) (a i).w) (u i)) :
    HasDerivAt (fun s => readout (fun i =>
        (extracted t (net s i) q d r .plain (shift (a i) (v i) s)).y))
      (∑ i, pairing (extracted t (net 0 i) q d r .plain (a i)) (v i)) 0 := by
  have forwardEq (s : ℝ) (i : Fin p) :
      (extracted t (net s i) q d r .plain (shift (a i) (v i) s)).y =
        localY (net s i) d (partialY (net s i) r (shift (a i) (v i) s)) := by
    rw [distributed h]
    rfl
  simp only [forwardEq, outputAdjoint]
  simp only [distributed h, pairing, reference, Finset.sum_add_distrib]
  simp only [↓reduceIte, reduceCtorEq, false_and, false_or, inputAdjoint]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine HasDerivAt.fun_sum fun i _ => ?_
  have localDeriv := backward_exact (fullX (net 0 i) d (a i).x) (u i) (a i).w (v i).w
    (if r == .biased then (a i).b else 0) (if r == .biased then (v i).b else 0)
    (fullG (net 0 i) d (a i).g)
  simp only [partialY, gather]
  have zero : (fun _ : Fin n => (0 : ℝ)) = (0 : Vec n) := rfl
  cases r <;> simp [shift, zero] at localDeriv ⊢ <;> exact localDeriv

#print axioms derivative
#print axioms distributed
end LinearOpsDist
