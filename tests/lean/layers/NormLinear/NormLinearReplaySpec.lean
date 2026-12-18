-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormLinearCorrectnessSpec

namespace NormLinearReplay
open NormLinearChecked NormMeta

inductive Recipe where
  | current | block1 | block2Input | block2Weight | block2Grad
  | mx8 | mx4 | nv4 | nvRow | nvRowX | nvRowW | nvSingle | nvInputSingle | nvStochastic
  deriving DecidableEq

structure Request where
  recipe : Recipe
  rms : Bool
  returnNorm : Bool
  dw : Bool
  cache : Bool
  first : Bool
  warm : Bool
  reentrant : Bool
  nonTN : Bool
  override : Bool
  dequant : Bool

structure Format where
  weight : Slot
  weightBoth : Slot
  input : Slot
  inputCol : Slot
  output : Slot

def expected (c : Request) (d : Dims) (f : Format) (reconstructible : Bool) : List Slot :=
  let dual := !(c.recipe == .current && c.nonTN) && !c.override
  let build := c.cache && (!c.warm || c.first || (!c.reentrant && dual && !reconstructible))
  let renew := c.cache && (c.first || (c.reentrant && dual && !reconstructible))
  let wt := if dual then f.weightBoth else f.weight
  let original := if !c.reentrant then wt else f.weight
  let saved := if !c.cache then wt
               else ref (if renew then "new_weight_workspace" else "weight_workspace")
  let z := if c.override && !c.dequant then
             if c.returnNorm then ref "ln_out" else bf [d.m,d.k]
           else if c.dw && dual then f.inputCol
           else if c.dw || c.returnNorm then f.input else none
  let out := bf [d.m,d.n]
  let aux := if c.returnNorm then bf [d.m,d.k] else none
  let stat := plain (dense [d.m]) "fp32" "gpu"
  [out, aux, if build then original else none,
   out, aux, if renew then wt else none,
   ref "inp", saved, ref "weight", none, ref "ln_weight", z,
   if c.rms then none else stat, stat, bf [d.m,d.k], bf [d.k],
   if c.rms then none else bf [d.k], if c.dw then bf [d.n,d.k] else none, none]

def mismatch (c : Request) :=
  c.recipe == .block2Weight && c.cache && !c.first && (c.reentrant || c.warm) && !c.override

structure Primary where
  recipe : Recipe
  rms : Bool
  returnNorm : Bool
  dw : Bool
  cache : Bool
  first : Bool
  train : Bool
  nonTN : Bool
  override : Bool
  dequant : Bool
  quantOut : Bool

def supportsOutput : Recipe → Bool
  | .mx4 | .nvRow | .nvRowX | .nvRowW => false
  | _ => true

def primarySlots (c : Primary) (d : Dims) (f : Format) : List Slot :=
  let out := if !c.train && c.quantOut && supportsOutput c.recipe then f.output else bf [d.m,d.n]
  let aux := if c.returnNorm then bf [d.m,d.k] else none
  let dual := !(c.recipe == .current && c.nonTN) && !c.override
  let z := if c.override && !c.dequant then
             if c.returnNorm then ref "ln_out" else bf [d.m,d.k]
           else if c.dw && dual then f.inputCol
           else if c.dw || c.returnNorm then f.input else none
  let stat := plain (dense [d.m]) "fp32" "gpu"
  [out, aux, none] ++ if c.train then
    [ref "inp", ref "weight", ref "weight", none, ref "ln_weight", z,
     if c.rms then none else stat, stat, bf [d.m,d.k], bf [d.k],
     if c.rms then none else bf [d.k], if c.dw then bf [d.n,d.k] else none, none]
    else List.replicate 13 none

end NormLinearReplay
