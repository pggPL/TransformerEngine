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

def routeExpert (o : Ops m n k e) (r : Route m n k e) (x : Vec m) (w : Vec k) :=
  let sent := pyForward o r false x w 0
  fun j => sent.x j * sent.w j

def weighted (o : Ops m n k e) (r : Route m n k e) (x : Vec m) (w : Vec k) :=
  (pyForward o r false x w (routeExpert o r x w)).y

def weightedGrad (o : Ops m n k e) (r : Route m n k e) (x : Vec m) (w : Vec k) (g : Vec m) :=
  let y := routeExpert o r x w
  let (sent, b) := pyTrain o r false false x w y 0 none g
  (pyTrain o r false false x w y (fun j => b.y j * sent.w j)
    (some (fun j => b.y j * sent.x j)) g).2

theorem distributed (h : Contract o exactConversions) (r : Route m n k e)
    (x : Vec m) (w : Vec k) (y : Vec n) {p : ℕ} (rank : Fin n → Fin p) (i : Fin m) :
    (pyForward o r false x w y).y i =
      ∑ a, scatter r.tokens (fun j => if rank j = a then y j else 0) i := by
  rw [forward_correct h]
  simp only [forward, scatter]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases same : r.tokens j = some i <;> simp [same]

theorem weighted_sum (h : Contract o exactConversions) (r : Route m n k e)
    (x : Vec m) (w : Vec k) (i : Fin m) :
    weighted o r x w i = x i * scatter r.tokens (gather r.weights w) i := by
  simp only [weighted, routeExpert, forward_correct h, forward, exactConversions,
    id_eq, scatter, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases same : r.tokens j = some i <;> simp [same, gather]

theorem dropped (h : Contract o exactConversions) (r : Route m n k e)
    (x : Vec m) (w : Vec k) (g : Vec m) (i : Fin k)
    (absent : ∀ j, r.weights j ≠ some i) : (weightedGrad o r x w g).w i = 0 := by
  simp [weightedGrad, training_correct h, backward, scatter, absent]

private theorem gather_path (r : Fin n → Option (Fin m)) (x dx : Vec m) (j : Fin n) :
    HasDerivAt (fun t => gather r (line x dx t) j) (gather r dx j) 0 := by
  cases h : r j with
  | none => simpa [gather,h] using (hasDerivAt_const (0 : ℝ) (0 : ℝ))
  | some i => simpa [gather,line,h] using
      (((hasDerivAt_id' (0 : ℝ)).mul_const (dx i)).const_add (x i))

theorem weighted_derivative (h : Contract o exactConversions) (r : Route m n k e)
    (x dx : Vec m) (w dw : Vec k) (g : Vec m) :
    let b := weightedGrad o r x w g
    HasDerivAt (fun t => pair g (weighted o r (line x dx t) (line w dw t)))
      (pair b.x dx + pair b.w dw) 0 := by
  have adj (y : Vec n) : pair g (scatter r.tokens y) = pair (gather r.tokens g) y := by
    rw [show pair g (scatter r.tokens y) = pair (scatter r.tokens y) g by simp [pair,mul_comm],
      ← gather_scatter]
    simp [pair,mul_comm]
  simp only [weightedGrad, weighted, routeExpert, training_correct h, forward_correct h,
    forward, backward, exactConversions, id_eq, Bool.false_eq_true, ite_false, Option.map_some,
    Option.getD_some, adj, ← gather_scatter]
  simp only [pair, ← Finset.sum_add_distrib]
  refine HasDerivAt.fun_sum fun j _ => ?_
  have step := ((gather_path r.tokens x dx j).fun_mul (gather_path r.weights w dw j)).const_mul
    (gather r.tokens g j)
  have zero {a} (z v : Vec a) : line z v 0 = z := by funext i; simp [line]
  simpa only [zero, mul_add, mul_assoc, mul_comm, mul_left_comm] using step

structure Expert (n p : Nat) where
  run : Vec n → Vec n → Vec p → Vec n
  pull : Vec n → Vec n → Vec p → Vec n → Vec n × Vec n × Vec p

variable {p : Nat} {q : Conversion m n}

def Local (a : Expert n p) (x w : Vec n) (θ : Vec p) : Prop :=
  ∀ dx dw dθ g,
    let (u,v,b) := a.pull x w θ g
    HasDerivAt (fun t => pair g (a.run (line x dx t) (line w dw t) (line θ dθ t)))
      (pair u dx + pair v dw + pair b dθ) 0

def network (o : Ops m n k e) (a : Expert n p) (r : Route m n k e)
    (x : Vec m) (w : Vec k) (θ : Vec p) :=
  let sent := pyForward o r false x w 0
  (pyForward o r false x w (a.run sent.x sent.w θ)).y

def networkGrad (o : Ops m n k e) (a : Expert n p) (r : Route m n k e)
    (x : Vec m) (w : Vec k) (θ : Vec p) (g : Vec m) :=
  let sent := pyForward o r false x w 0
  let y := a.run sent.x sent.w θ
  let incoming := (pyTrain o r false false x w y 0 none g).2.y
  let (u,v,b) := a.pull sent.x sent.w θ incoming
  ((pyTrain o r false false x w y u (some v) g).2,b)

def surrogate (q : Conversion m n) (a : Expert n p) (r : Route m n k e)
    (x dx : Vec m) (w dw : Vec k) (θ dθ : Vec p) (g : Vec m) (t : ℝ) :=
  let z := gather r.tokens (line (q.dispatch x) dx t)
  let v := gather r.weights (line w dw t)
  pair (q.combineB g) (scatter r.tokens (a.run z v (line θ dθ t)))

private theorem gather_line (s : Fin n → Option (Fin m)) (x dx : Vec m) (t : ℝ) :
    gather s (line x dx t) = line (gather s x) (gather s dx) t := by
  funext j
  cases h : s j <;> simp [gather,h,line]

private theorem pair_scatter (s : Fin n → Option (Fin m)) (g : Vec m) (y : Vec n) :
    pair g (scatter s y) = pair (gather s g) y := by
  rw [show pair g (scatter s y) = pair (scatter s y) g by simp [pair,mul_comm],
    ← gather_scatter]
  simp [pair,mul_comm]

theorem straight_through (h : Contract o q) (fp : q.fp32 = id)
    (a : Expert n p) (r : Route m n k e)
    (x dx : Vec m) (w dw : Vec k) (θ dθ : Vec p) (g : Vec m)
    (child : Local a (gather r.tokens (q.dispatch x)) (gather r.weights w) θ) :
    let (b,t) := networkGrad o a r x w θ g
    HasDerivAt (surrogate q a r x dx w dw θ dθ g)
      (pair b.x dx + pair b.w dw + pair t dθ) 0 := by
  unfold surrogate
  simp only [networkGrad, training_correct h, forward_correct h, forward, backward, fp,
    id_eq, Bool.false_eq_true, ite_false, Option.map_some, Option.getD_some,
    gather_line, pair_scatter, ← gather_scatter]
  exact child _ _ _ _

theorem network_derivative (h : Contract o exactConversions)
    (a : Expert n p) (r : Route m n k e)
    (x dx : Vec m) (w dw : Vec k) (θ dθ : Vec p) (g : Vec m)
    (child : Local a (gather r.tokens x) (gather r.weights w) θ) :
    let (b,t) := networkGrad o a r x w θ g
    HasDerivAt (fun s => pair g (network o a r (line x dx s) (line w dw s) (line θ dθ s)))
      (pair b.x dx + pair b.w dw + pair t dθ) 0 := by
  have eq : (fun s => pair g (network o a r (line x dx s) (line w dw s) (line θ dθ s))) =
      surrogate exactConversions a r x dx w dw θ dθ g := by
    funext s
    simp [network, forward_correct h, forward, surrogate, exactConversions]
  rw [eq]
  exact straight_through h rfl a r x dx w dw θ dθ g child

#print axioms straight_through
#print axioms network_derivative

#print axioms distributed
#print axioms weighted_sum
#print axioms dropped
#print axioms weighted_derivative
#print axioms metadata
#print axioms derivative

end MoE.Check
