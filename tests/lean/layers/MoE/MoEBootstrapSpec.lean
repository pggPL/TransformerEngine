-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace MoE.Bootstrap

structure Group where
  ranks : Nat
  topK : Nat
  capacity : Option Nat
  drop : Bool
  zeroCopy : Bool
  symmetric : Bool
  active : Bool
  hasSm : Bool
  budget : Nat

def Valid (g : Group) : Prop :=
  g.active = false ∧ 2 ≤ g.ranks ∧ 0 < g.topK ∧
  (g.hasSm → g.budget = 0) ∧ (g.zeroCopy → g.symmetric) ∧
  match g.capacity with
  | none => g.drop = false ∧ g.zeroCopy = false
  | some cap => 0 < cap

structure Runtime where
  autocast : Bool
  castBF : Bool
  delayFirst : Bool
  delaySecond : Bool
  outputBuffer : Bool
  gradBuffer : Bool
  contiguous : Bool
  indices : Nat
  eager : Bool
  capture : Bool

def Supported (x : Runtime) : Prop :=
  (x.autocast → x.castBF) ∧ x.delayFirst = false ∧ x.delaySecond = false ∧
  x.outputBuffer = false ∧ x.gradBuffer = false ∧ x.contiguous ∧
  (x.indices = 32 ∨ x.indices = 64) ∧ (x.eager → x.capture = false)

inductive Verdict where
  | proceed | warning | reject
  deriving DecidableEq

end MoE.Bootstrap
