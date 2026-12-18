-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMLATraining
import MLACorrectness
import Mathlib.Algebra.Group.Basic

namespace MLA.Training
variable {T R : Type}

def expected (s : Model T) (add : T → T → T) (c : Flags) (x w g main old : T) : Delivery T :=
  let dw := s.dw c.fp8 g x
  let grad := if c.prior then some old else none
  let queued := if c.prior then some (add old dw) else some dw
  ⟨s.dx c.fp8 g w, if c.fuse || c.delay then none else some dw, dw,
    if c.fuse then add main dw else main, if c.delay && !c.fuse then queued else grad,
    c.delay, c.fuse⟩

theorem delivery (s : Model T) (add : T → T → T) (c : Flags) (x w g main old : T) :
    observed s add c x w g main old = expected s add c x w g main old := by
  cases h : c.fp8 <;> cases f : c.fuse <;> cases d : c.delay <;> cases p : c.prior <;>
    simp [observed, expected, h, f, d, p]

def operands (s : Model T) (a : Input T) (f z : Bool) :=
  (s.encode f (s.norm z a.x a.gamma), s.pull a.dq a.cos a.sin)

def run (s : Model T) (c : Flags) (add : T → T → T) (a : Input T) (z : Bool)
    (main old : T) :=
  let (x, g) := operands s a c.fp8 z
  observed s add c x a.w g main old

def ops (s : Model T) (c : Flags) (add : T → T → T) (main old : T) : Ops T where
  norm f z x g := s.encode f (s.norm z x g)
  stat := s.rmsInv
  project _ x w cos sin := s.quantize (s.rotate (s.matmul x w) cos sin)
  rotateBack := s.pull
  linearBack f fuse delay g x w :=
    let b := observed s add {c with fp8 := f, fuse, delay} x w g main old
    (b.dx, b.returned)
  normBack := s.normGrad

theorem helper_contracts (s : Model T) (c : Flags) (add : T → T → T) (main old : T) :
    Contracts (ops s c add main old) s := by
  refine ⟨by intros; rfl, by intros; rfl, by intros; rfl, by intros; rfl, ?_, by intros; rfl⟩
  intros
  simp only [ops, delivery, expected]

theorem committed_adjoint [AddMonoid R] {s : Model T} {j : Differential T}
    {pair : T → T → R} (c : Flags) (z : Bool) (adj : Adjoints pair s j c.fp8 z)
    (a : Input T) (d : Direction T) (add : T → T → T) (main old : T) :
    let out := extracted (ops s c add main old) a c.fp8 z c.fuse c.delay
    pairing pair d out (run s c add a z main old).increment =
      pair a.dq (jvp s j a d c.fp8 z) := by
  apply backward_adjoint (helper_contracts s c add main old) adj
  intro _
  simp only [run, operands, delivery, expected]

structure State (T : Type) where
  main : T
  grad : Option T

structure Batch (T : Type) where
  data : Input T
  flags : Flags
  centered : Bool

section
variable [AddMonoid T]

def total (state : State T) : T := state.main + state.grad.getD 0

def step (s : Model T) (state : State T) (batch : Batch T) : State T :=
  let c := { batch.flags with prior := state.grad.isSome }
  let b := run s c (· + ·) batch.data batch.centered state.main (state.grad.getD 0)
  ⟨b.main, match b.returned with
    | none => b.grad
    | some dw => some (b.grad.getD 0 + dw)⟩

def weight (s : Model T) (batch : Batch T) :=
  let f := batch.flags.fp8
  let (x, g) := operands s batch.data f batch.centered
  s.dw f g x

end

theorem step_total [AddCommMonoid T] (s : Model T) (state : State T) (b : Batch T) :
    total (step s state b) = total state + weight s b := by
  cases h : state.grad <;> cases f : b.flags.fuse <;> cases d : b.flags.delay <;>
    simp [step, total, run, weight, delivery, expected, h, f, d] <;> ac_rfl

theorem repeated [AddCommMonoid T] (s : Model T) (state : State T) (batches : List (Batch T)) :
    total (batches.foldl (step s) state) =
      (batches.map (weight s)).foldl (· + ·) (total state) := by
  induction batches generalizing state with
  | nil => rfl
  | cons b tail ih => simp only [List.foldl_cons, List.map_cons, ih, step_total]

theorem overwrite_iff [AddGroup T] (s : Model T) (c : Flags) (x w g main old : T)
    (fused : c.fuse) (_marked : c.overwrite) :
    (observed s (· + ·) c x w g main old).main = s.dw c.fp8 g x ↔ main = 0 := by
  simp only [delivery, expected, fused, ite_true]
  constructor
  · intro h
    exact add_right_cancel (h.trans (zero_add _).symm)
  · rintro rfl
    exact zero_add _

#print axioms delivery
#print axioms helper_contracts
#print axioms committed_adjoint
#print axioms repeated
#print axioms overwrite_iff
end MLA.Training
