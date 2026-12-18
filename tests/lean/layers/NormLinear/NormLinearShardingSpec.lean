-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormLinearCorrectnessSpec

namespace NormLinearFSDP
open NormLinearChecked NormMeta

structure Request where
  x32 : Bool
  w32 : Bool
  rms : Bool
  fp8 : Bool
  nonTN : Bool
  dx : Bool
  dw : Bool
  trainB : Bool
  returnNorm : Bool
  override : Bool
  dequant : Bool

@[ext] structure Observation where
  outputs : List Slot
  gradients : Option (List Slot)

inductive Event where
  | quantize | dgrad | clear

def profile (c : Request) : Profile :=
  ⟨c.trainB, c.x32, c.w32, c.rms, c.fp8, c.nonTN, true, c.dx, c.dw, true, c.returnNorm,
    false, false, false, c.override, c.dequant⟩

def expected (c : Request) (d : Dims) : Observation :=
  let slots := metadata (profile c) d "bf16"
  let weight := if c.fp8 || c.w32 then none else ref "weight"
  ⟨((slots.take 19).set 4 weight).set 12 weight, some (slots.drop 19)⟩

def failure (c : Request) : Bool := c.w32 && !c.fp8

end NormLinearFSDP
