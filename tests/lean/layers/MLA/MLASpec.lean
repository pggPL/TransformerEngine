-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace MLA

structure Input (T : Type) where
  x : T
  gamma : T
  w : T
  cos : T
  sin : T
  dq : T

structure Output (T : Type) where
  q : T
  dx : T
  dgamma : T
  dw : Option T

structure Ops (T : Type) where
  norm : Bool → Bool → T → T → T
  stat : T → T
  project : Bool → T → T → T → T → T
  rotateBack : T → T → T → T
  linearBack : Bool → Bool → Bool → T → T → T → T × Option T
  normBack : Bool → T → T → T → T → T × T

structure Model (T : Type) where
  norm : Bool → T → T → T
  rmsInv : T → T
  encode : Bool → T → T
  matmul : T → T → T
  rotate : T → T → T → T
  quantize : T → T
  pull : T → T → T → T
  dx : Bool → T → T → T
  dw : Bool → T → T → T
  normGrad : Bool → T → T → T → T → T × T

variable {T : Type}

structure Contracts (o : Ops T) (s : Model T) : Prop where
  norm : ∀ f z x g, o.norm f z x g = s.encode f (s.norm z x g)
  stat : ∀ x, o.stat x = s.rmsInv x
  project : ∀ f x w c r, o.project f x w c r = s.quantize (s.rotate (s.matmul x w) c r)
  rotateBack : ∀ dq c r, o.rotateBack dq c r = s.pull dq c r
  linearBack : ∀ f fuse delay d x w,
    o.linearBack f fuse delay d x w =
      (s.dx f d w, if fuse || delay then none else some (s.dw f d x))
  normBack : ∀ z d x stat g, o.normBack z d x stat g = s.normGrad z d x stat g

def reference (s : Model T) (a : Input T) (fp8 centered fuse delay : Bool) : Output T :=
  let v := s.encode fp8 (s.norm centered a.x a.gamma)
  let q := s.quantize (s.rotate (s.matmul v a.w) a.cos a.sin)
  let d := s.pull a.dq a.cos a.sin
  let grad := s.normGrad centered (s.dx fp8 d a.w) a.x (s.rmsInv a.x) a.gamma
  ⟨q, grad.1, grad.2, if fuse || delay then none else some (s.dw fp8 d v)⟩

end MLA
