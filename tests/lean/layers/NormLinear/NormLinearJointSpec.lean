-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormLinearAdmission

namespace NormLinearJoint
open NormLinearPublic NormLinearChecked NormLinear NormMeta

structure Request where
  rms : Bool := false
  returnNorm : Bool := false
  bias : Bool := true
  trainB : Bool := true
  dx : Bool := true
  dw : Bool := true
  fp8 : Bool := false
  fuse : Bool := false
  delay : Bool := false
  overwrite : Bool := false
  first : Bool := false
  later : Bool := false
  compile : Bool := true

def plan (c : Request) : Train :=
  ⟨⟨c.rms, false, false, c.returnNorm, false, c.bias, false, c.trainB, c.dx, c.dw⟩,
   c.fp8, c.fuse, c.delay, c.overwrite, c.first, c.later⟩

def config (c : Request) : Config :=
  { localConfig (plan c) with compiling := c.compile }

def route (c : Request) : Dispatch :=
  ⟨⟨true, c.dx, c.fp8, c.fuse, c.delay, false, false, false, false, true, false, false⟩,
   c.compile, false, c.first || c.later, c.first, false⟩

def shape (c : Request) : Profile :=
  ⟨c.trainB, false, false, c.rms, c.fp8, true, true, c.dx, c.dw, c.bias,
   c.returnNorm, c.first || c.later, c.first, false, false, false⟩

def boundary (c : Request) (d : Dims) : List Slot :=
  let slots := metadata (shape c) d "bf16"
  let slots := if c.fuse || c.delay then slots.set 22 none else slots
  if c.delay && !c.fp8 then slots.set 23 none else slots

def skipped (c : Request) := !c.fp8 && c.bias && c.trainB && !c.dw

end NormLinearJoint
