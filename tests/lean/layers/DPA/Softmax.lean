-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSoftmax

namespace Softmax
open LinearMeta

def selected (m : T) : Kind → Option T
  | .masked => some m
  | _ => none

def reuse (c : Flags) := c.overwrite && !c.compiled && !c.grad && c.dyBase && c.yBase

theorem calls (p : Ops T) (x m s g : T) (c : Flags) (k : Kind) :
    let y := p.fwd k x (selected m k) s
    real p x m s g c k = (y, p.bwd k g y s (reuse c)) := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> cases k <;> rfl

theorem adjoint {T R : Type} (p : Ops T) (x m s g v : T) (c : Flags) (k : Kind)
    (pair : T → T → R) (run jvp : T → T)
    (hf : p.fwd k x (selected m k) s = run x)
    (hb : ∀ b, pair (p.bwd k g (run x) s b) v = pair g (jvp v)) :
    let r := real p x m s g c k
    r.1 = run x ∧ pair r.2 v = pair g (jvp v) := by
  rw [calls, hf]
  exact ⟨rfl, hb _⟩

structure Info where
  layout : Layout
  dtype : DType
  device : Nat

def contiguous (x : Info) := { x with layout := dense x.layout.shape }

def geometry : Ops Info where
  fwd _ x _ _ := contiguous x
  bwd _ g _ _ _ := contiguous g
  emptyLike x force := if force then contiguous x else x

theorem agreement_iff (x m s g : Info) (c : Flags) (k : Kind) :
    real geometry x m s g c k = fake geometry x m s g c k ↔
      x.layout.strides = contiguousStrides x.layout.shape := by
  rw [calls]
  rcases x with ⟨⟨shape, strides⟩, dtype, device⟩
  cases k <;> simp [fake, geometry, contiguous, dense, eq_comm]

theorem transposed (m s g : Info) (c : Flags) :
    let x : Info := ⟨⟨[2,4,32,64], [8192,2048,1,32]⟩, .bf16, 0⟩
    real geometry x m s g c .masked ≠ fake geometry x m s g c .masked := by
  intro x
  rw [Ne, agreement_iff]
  decide

#print axioms calls
#print axioms adjoint
#print axioms agreement_iff
#print axioms transposed
end Softmax
