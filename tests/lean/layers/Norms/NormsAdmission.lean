-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Norms
import ExtractedNormsAdmission

namespace NormPublic
open TENorm

def constructorOK (c : Constructor) :=
  if c.wrapper then (c.shape != c.hidden) && !(c.dtype && c.paramsDtype)
  else c.shape && !c.hidden && !c.paramsDtype && !c.sequence

def forwardOK (c : Invocation) :=
  (!c.metaDevice || c.reset) && !c.extra && !c.keyword && !c.mismatch &&
    !(c.compile && !c.quantized && c.strided)

def ValidConfig (c : Constructor) (f : Invocation) :=
  constructorOK c = true ∧ forwardOK f = true

theorem valid_iff_python (c : Constructor) (f : Invocation) :
    ValidConfig c f ↔ constructed c = true ∧ accepted f = true := by
  have hc : constructed c = constructorOK c := by
    rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl
  have hf : accepted f = forwardOK f := by
    rcases f with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl
  rw [hc, hf]
  rfl

def active (c : Requests) :=
  c.enabled && (c.inp || c.weight || (c.layer && c.bias))

theorem tape_correct (c : Requests) :
    tape c = ⟨active c, if active c then 2 + c.layer.toNat else 0,
      active c, active c, active c && c.layer⟩ := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

def delivered (c : Requests) :=
  ((tape c).dx && c.inp, (tape c).dw && c.weight, (tape c).db && c.bias)

theorem delivery (c : Requests) :
    delivered c = (c.enabled && c.inp, c.enabled && c.weight, c.enabled && c.layer && c.bias) := by
  unfold delivered
  rw [tape_correct]
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

noncomputable section
variable {m n : Nat} {k : Native m n}

theorem public_correct (a : Constructor) (f : Invocation)
    (acceptedCall : constructed a = true ∧ accepted f = true)
    (h : Contracts k) (c : Requests) (zero : Bool) (x g : Mat m n) (w b : Vec n)
    {eps : ℝ} (he : 0 < eps) :
    ValidConfig a f ∧
      extracted k c.layer (tape c).active zero x g w b eps =
      reference c.layer (active c) zero x g w b eps := by
  refine ⟨(valid_iff_python a f).mpr acceptedCall, ?_⟩
  rw [tape_correct]
  exact norms_correct h _ _ _ _ _ _ _ he

theorem delivered_derivative (h : Contracts k) (c : Requests) (zero : Bool)
    (x u g : Mat m n) (w b v z : Vec n) {eps : ℝ} (he : 0 < eps) (ht : active c = true) :
    HasDerivAt (fun t => pair g
        (extracted k c.layer (tape c).active zero (move x (if c.inp then u else 0) t) g
          (shift w (if c.weight then v else 0) t)
          (shift b (if c.layer && c.bias then z else 0) t) eps).1)
      (let grad := (extracted k c.layer (tape c).active zero x g w b eps).2.getD (0, 0, none)
       pair (if (delivered c).1 then grad.1 else 0) u +
       dot (if (delivered c).2.1 then grad.2.1 else 0) v +
       dot (if (delivered c).2.2 then grad.2.2.getD 0 else 0) z) 0 := by
  have enabled := (Bool.and_eq_true _ _).mp ht |>.1
  have htape : (tape c).active = true := by rw [tape_correct]; exact ht
  have d := norms_derivative h c.layer zero x (if c.inp then u else 0) g w b
    (if c.weight then v else 0) (if c.layer && c.bias then z else 0) he
  rw [htape, delivery, enabled]
  convert d using 1
  cases i : c.inp <;> cases j : c.weight <;> cases z' : c.layer && c.bias <;>
    simp [pair, dot, z']

abbrev Batch (m n : Nat) := Mat m n × Mat m n
abbrev Buffers (n : Nat) := Vec n × Vec n

def increment (op : Native m n) (c : Requests) (zero : Bool) (w b : Vec n)
    (eps : ℝ) (p : Batch m n) : Buffers n :=
  let g := (extracted op c.layer (tape c).active zero p.1 p.2 w b eps).2.getD (0, 0, none)
  (if (delivered c).2.1 then g.2.1 else 0,
   if (delivered c).2.2 then g.2.2.getD 0 else 0)

def accumulate (inc : Batch m n → Buffers n) (start : Buffers n) (xs : List (Batch m n)) :=
  xs.foldl (fun s p => s + inc p) start

theorem accumulated (inc : Batch m n → Buffers n) (start : Buffers n)
    (xs : List (Batch m n)) :
    accumulate inc start xs = start + (xs.map inc).sum := by
  induction xs generalizing start with
  | nil => simp [accumulate]
  | cons p xs ih =>
    change accumulate inc (start + inc p) xs = _
    rw [ih]
    simp [add_assoc]

private theorem dot_add (a b t : Vec n) : dot (a+b) t = dot a t + dot b t := by
  simp [dot, add_mul, Finset.sum_add_distrib]

theorem accumulated_derivative (h : Contracts k) (c : Requests) (zero : Bool)
    (w b v z : Vec n) {eps : ℝ} (he : 0 < eps) (ht : active c = true)
    (xs : List (Batch m n)) :
    let score := fun (t : ℝ) (p : Batch m n) => pair p.2
      (extracted k c.layer (tape c).active zero p.1 p.2
        (shift w (if c.weight then v else 0) t)
        (shift b (if c.layer && c.bias then z else 0) t) eps).1
    let result := accumulate (increment k c zero w b eps) 0 xs
    HasDerivAt (fun t => (xs.map (score t)).sum)
      (dot result.1 v + dot result.2 z) 0 := by
  intro score
  let inc := increment k c zero w b eps
  change HasDerivAt _ (dot (accumulate inc 0 xs).1 v + dot (accumulate inc 0 xs).2 z) 0
  rw [accumulated, zero_add]
  induction xs with
  | nil => simpa [dot] using hasDerivAt_const (0 : ℝ) (0 : ℝ)
  | cons p xs ih =>
    have one : HasDerivAt (fun t => score t p)
        (dot (inc p).1 v + dot (inc p).2 z) 0 := by
      have fixed (t : ℝ) : move p.1 0 t = p.1 := by funext i j; simp [move, shift]
      simpa [score, inc, increment, fixed, pair, dot] using
        delivered_derivative h c zero p.1 0 p.2 w b v z he ht
    simp only [List.map_cons, List.sum_cons, Prod.fst_add, Prod.snd_add, dot_add]
    rw [add_add_add_comm]
    exact one.fun_add ih

end
#print axioms valid_iff_python
#print axioms tape_correct
#print axioms delivery
#print axioms public_correct
#print axioms delivered_derivative
#print axioms accumulated
#print axioms accumulated_derivative
end NormPublic
