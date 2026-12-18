-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormLinearCorrectness

namespace NormLinearPublic

inductive Recipe where
  | plain | current | delayed | block1 | block2Input | block2Weight | block2Grad
  | mx8 | mx4 | nv4 | nvRow | nvRowX | nvRowW | nvSingle | nvInputSingle | nvStochastic
  | identity | hybrid
  deriving DecidableEq

inductive Precision where
  | plain | normal | high | dequant
  deriving DecidableEq

structure Constructor where
  rms : Bool := false
  badNorm : Bool := false
  badMode : Bool := false
  row : Bool := false
  column : Bool := false
  multi : Bool := false
  sp : Bool := false
  delay : Bool := false
  ag : Bool := false
  rsD : Bool := false
  bulkD : Bool := false
  bulkW : Bool := false
  named : Bool := true
  ready : Bool := true
  odd : Bool := false
  split : Bool := false
  badSize : Bool := false
  unaligned : Bool := false
  primary : Bool := false

structure Config where
  args : Constructor
  recipe : Recipe
  precision : Precision
  compiling : Bool

def ModelScope (c : Config) : Prop :=
  (c.precision = .plain ↔ c.recipe = .plain ∨ c.recipe = .identity)

def Constructible (c : Constructor) : Prop :=
  c.badNorm = false ∧ c.badMode = false ∧ c.row = false ∧
  (c.delay = true → c.bulkW = false) ∧
  (c.split = true → c.primary = false ∧ c.badSize = false) ∧
  (c.column = true → c.multi = true →
    c.odd = false ∧ (c.split = true → c.unaligned = false) ∧
    (c.sp = true → (c.ag || c.rsD || c.bulkD || c.bulkW) = true →
      c.named = true ∧ c.ready = true))

def ValidConfig (c : Config) : Prop :=
  Constructible c.args ∧
  match c.recipe with
  | .plain | .identity => c.precision = .plain
  | .delayed => c.precision = .normal ∧ c.compiling = false
  | _ => c.precision ≠ .plain

structure Overlap where
  column : Bool
  multi : Bool
  sp : Bool
  ag : Bool
  rsD : Bool
  rsF : Bool
  bulkD : Bool
  bulkW : Bool
  mp : Bool

@[ext] structure Transport where
  multi : Bool
  sequence : Bool
  ag : Bool
  rsD : Bool
  bulkD : Bool
  bulkW : Bool

def transport (c : Overlap) : Transport :=
  let seq := c.sp && c.multi
  let active := seq && c.column
  let bulk := active && !c.mp && !c.rsD
  ⟨c.multi, seq, active && c.ag, active && (c.rsD || (c.mp && c.bulkD)),
   bulk && c.bulkD, bulk && c.bulkW⟩

structure Dispatch extends NormLinearChecked.Admission where
  compile : Bool
  fsdp2 : Bool
  known : Bool
  first : Bool
  hit : Bool

@[ext] structure Routing where
  custom : Bool
  cache : Bool
  attached : Bool
  known : Bool
  first : Bool
  output : Bool
  inputGrad : Bool

def target (c : Dispatch) : Routing :=
  let active := c.compile && NormLinearChecked.supported c.toAdmission
  let cache := !c.fsdp2 && (c.known || c.skip)
  let first := c.known && c.first && !c.skip
  ⟨active, cache, cache && c.hit && !(first && active), c.known || c.skip, first,
   c.fp8 && c.quantOut, c.fp8 && c.train && c.quantIn⟩

structure Wiring extends NormLinear.Flags where
  gathered : Bool
  fuse : Bool
  delay : Bool

@[ext] structure Arguments where
  rms : Bool
  centered : Bool
  hasBeta : Bool
  applyBias : Bool
  db : Bool
  dx : Bool
  dw : Bool
  returnInput : Bool
  returnNorm : Bool
  gathered : Bool
  fuse : Bool
  delay : Bool

def expected (c : Wiring) : Arguments :=
  let apply := c.bias && !c.returnB
  ⟨c.rms, c.centered, !c.rms, apply, apply && c.trainB, c.dx, c.dw,
   c.returnInput, c.returnNorm, c.returnNorm && c.gathered, c.fuse, c.delay⟩

end NormLinearPublic
