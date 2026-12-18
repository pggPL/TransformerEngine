-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring

namespace TEActivation

inductive Op
  | GELU | GEGLU | GLU | QGELU | QGEGLU | ReLU | ReGLU | SReLU | SReGLU | SiLU
  | SwiGLU | SiTUGLU | ClampedSwiGLU

inductive Scaled
  | ScaledSReLU | ScaledSwiGLU | ScaledSiTUGLU | ScaledClampedQGeGLU

structure Params where
  beta1 : ℝ
  beta2 : ℝ
  limit : ℝ
  alpha : ℝ
  offset : ℝ

structure Quant (X Y : Type) where
  out : Option (Y → Y)
  grad : Option (X → X)
  cache : X → X

structure Native (X Y S : Type) where
  forward : String → X → Option (Y → Y) → List ℝ → Y
  backward : String → Y → X → Option (X → X) → List ℝ → X
  scaled : String → X → S → List ℝ → ℕ → Y
  scaledGrad : String → Y → X → S → List ℝ → ℕ → Bool → X × Option S
  unpack : X → X
  pack : X → X

def Op.kernel : Op → String
  | .GELU => "gelu" | .GEGLU => "geglu" | .GLU => "glu"
  | .QGELU => "qgelu" | .QGEGLU => "qgeglu"
  | .ReLU => "relu" | .ReGLU => "reglu" | .SReLU => "srelu" | .SReGLU => "sreglu"
  | .SiLU => "silu" | .SwiGLU => "swiglu" | .SiTUGLU => "situglu"
  | .ClampedSwiGLU => "clamped_swiglu"

def Op.grad (k : Op) := if let .ClampedSwiGLU := k then "clamped_dswiglu" else "d" ++ k.kernel

def Op.args (p : Params) : Op → List ℝ
  | .SiTUGLU => [p.beta1, p.beta2]
  | .ClampedSwiGLU => [p.limit, p.alpha, p.offset]
  | _ => []

def Op.blocks : Op → Bool
  | .SwiGLU | .SiTUGLU | .ClampedSwiGLU => true
  | _ => false

def Scaled.base : Scaled → Op
  | .ScaledSReLU => .SReLU
  | .ScaledSwiGLU => .SwiGLU
  | .ScaledSiTUGLU => .SiTUGLU
  | .ScaledClampedQGeGLU => .ClampedSwiGLU

end TEActivation
