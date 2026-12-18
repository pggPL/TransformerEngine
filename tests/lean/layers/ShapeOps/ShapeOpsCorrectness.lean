-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedShapeOpsCorrectness
import Fuser

namespace ShapeMeta
open ShapeOps

structure Rules where
  viewStrides : Slot → List Nat → Option (List Nat)
  fresh : Slot → Nat
  different : ∀ x, fresh x ≠ x.storage

def allocated (r : Rules) (x : Slot) (shape : List Nat) : Slot :=
  ⟨shape, LinearMeta.contiguousStrides shape, x.dtype, x.device, r.fresh x⟩

def reshape (r : Rules) (x : Slot) (shape : List Nat) : Slot :=
  match r.viewStrides x shape with
  | none => allocated r x shape
  | some strides => {x with shape, strides}

def compatible (x y : Slot) :=
  x.shape = y.shape ∧ x.dtype = y.dtype ∧ x.device = y.device

structure Contracts (r : Rules) (p : Primitives) : Prop where
  view : ∀ x shape, x.shape.prod = shape.prod → p.reshape x shape = reshape r x shape
  fresh : ∀ x y, compatible x y → p.add x y = allocated r x x.shape
  update : ∀ x y, compatible x y → p.addInto x y = x

structure Valid (a : Arguments) (op : Op) : Prop where
  shape : a.x.shape.prod = a.target.prod
  gradient : a.g.shape = if op = .reshape then a.target else a.x.shape
  extra : compatible a.e a.x
  extraGrad : compatible a.h a.g

def add (r : Rules) (inPlace : Bool) (x : Slot) :=
  if inPlace then x else allocated r x x.shape

def expected (r : Rules) (c : Config) (a : Arguments) (op : Op) : Observation :=
  let y := if op = .reshape then reshape r a.x a.target
    else if op = .add then add r c.inPlace a.e else a.x
  let dx := if op = .reshape then reshape r a.g a.x.shape
    else if op == .fork && c.consumed then add r c.inPlace a.h else a.g
  ⟨y, if op = .fork then some a.x else none,
   if c.grad then some dx else none, if op == .add && c.grad then some a.g else none,
   if op == .reshape && c.grad then some a.x.shape else none,
   a.e, a.h, op == .add && c.inPlace, op == .fork && c.grad && c.consumed && c.inPlace⟩

variable {p real fake : Primitives} {r : Rules} {a : Arguments} {op : Op}

theorem metadata (h : Contracts r p) (ok : Valid a op) (c : Config) :
    extracted p c a op = expected r c a op := by
  have restore : a.g.shape.prod = a.x.shape.prod := by
    rw [ok.gradient]
    split <;> simp [ok.shape]
  cases op <;> cases g : c.grad <;> cases u : c.consumed <;> cases i : c.inPlace <;>
    simp [extracted, expected, add, g, u, i, h.view _ _ ok.shape, h.view _ _ restore,
      h.fresh _ _ ok.extra, h.fresh _ _ ok.extraGrad, h.update _ _ ok.extra,
      h.update _ _ ok.extraGrad]

theorem fake_real (hr : Contracts r real) (hf : Contracts r fake) (ok : Valid a op)
    (c : Config) (compiling badKw extras opaqueOK childOK : Bool) (custom : Observation) :
    TEFuser.run (TEFuser.useCustom compiling false badKw extras opaqueOK childOK)
      (extracted fake c a op) custom = extracted real c a op := by
  rw [TEFuser.unregistered, metadata hf ok, metadata hr ok]

theorem reshape_alias (r : Rules) (x : Slot) (s : List Nat) :
    (reshape r x s).storage = x.storage ↔ (r.viewStrides x s).isSome := by
  cases h : r.viewStrides x s <;> simp [reshape, allocated, h, r.different]

#print axioms metadata
#print axioms fake_real
#print axioms reshape_alias
#print axioms ShapeOps.backward_derivative

end ShapeMeta
