-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Parallel

namespace ParallelLinear

inductive Recipe where
  | plain | current | delayed | block1 | block2Input | block2Weight | block2Grad
  | mx8 | mx4 | nv4 | nvRow | nvRowX | nvRowW | nvSingle | nvInputSingle | nvStochastic
  | identity | hybrid
  deriving DecidableEq, Repr

inductive Backend where
  | direct | ub | mp | retained
  deriving DecidableEq, Repr

inductive Overlap where
  | off | agF | rsD | agFrsD | bulkD | bulkW | bulkDW | agFbulkD | agFbulkW | agFbulkDW
  | rsF | agD | rsFagD
  deriving DecidableEq, Repr

inductive Sharding where
  | off | manual | fsdp2
  deriving DecidableEq, Repr

inductive Replay where
  | off | reentrant | nonReentrant
  deriving DecidableEq, Repr

inductive Micro where
  | off | first | later | hit | refresh
  deriving DecidableEq, Repr

inductive BiasMode where
  | absent | use | frozen | returnB | returnFrozen
  deriving DecidableEq, Repr

inductive Request where
  | both | dx | dw | neither | quantBoth | quantDX | inference | output
  deriving DecidableEq, Repr

inductive Write where
  | direct | delayed | fused | delayedFused | overwrite | delayedOverwrite
  deriving DecidableEq, Repr

structure Route where
  recipe : Recipe
  mode : Mode
  overlap : Overlap
  backend : Backend
  deriving DecidableEq

structure LinearConfig extends Route where
  precision : Precision
  sharding : Sharding
  request : Request
  micro : Micro
  write : Write
  bias : BiasMode
  replay : Replay
  save : Bool
  compiling : Bool
  extra : Bool

def recipes : List Recipe :=
  [.plain, .current, .delayed, .block1, .block2Input, .block2Weight, .block2Grad,
   .mx8, .mx4, .nv4, .nvRow, .nvRowX, .nvRowW, .nvSingle, .nvInputSingle, .nvStochastic,
   .identity, .hybrid]

def routes : List Route := do
  let r ← recipes
  let d ← ([.single, .column, .row, .colSP, .rowSP] : List Mode)
  let b ← ([.direct, .ub, .mp, .retained] : List Backend)
  if b == .direct then return ⟨r, d, .off, b⟩
  else
    guard (r == .plain || r == .current || r == .delayed || r == .mx8 ||
      (r == .nv4 && b != .ub))
    let links : List Overlap := match d with
      | .colSP => [.agF, .rsD, .agFrsD] ++ (if b == .ub then
          [.bulkD, .bulkW, .bulkDW, .agFbulkD, .agFbulkW, .agFbulkDW] else [])
      | .rowSP => [.rsF, .agD, .rsFagD]
      | _ => []
    return ⟨r, d, ← links, b⟩

def Route.precisions (r : Route) : List Precision :=
  match r.recipe with
  | .plain | .identity => [.plain]
  | .delayed => [.normal]
  | _ => [.normal, .high, .dequant]

def Route.batches (r : Route) (s : Sharding) : List Micro :=
  if r.recipe == .hybrid || r.recipe == .identity then [.off]
  else if s == .fsdp2 || r.recipe == .plain then [.off, .first, .later]
  else [.off, .first, .later, .hit, .refresh]

def Route.boundary (r : Route) : Bool :=
  match r.recipe with
  | .plain | .mx4 | .identity | .hybrid | .nvRow | .nvRowX | .nvRowW => false
  | _ => true

def Route.mp (r : Route) := r.backend == .mp || r.backend == .retained

def Route.requests (r : Route) (p : Precision) : List Request :=
  let ordinary : List Request := [.both, .dx, .dw, .neither]
  -- A bulk overlap needs both GEMMs. Overrides disable backward overlap.
  if p == .high || p == .dequant then ordinary
  else match r.overlap with
  | .bulkD | .agFbulkD => [.both] ++ (if r.boundary then [.quantBoth] else [])
  | .bulkW | .bulkDW | .agFbulkW | .agFbulkDW => [.both]
  | _ => ordinary ++ (if r.boundary && !(r.mp && (r.overlap == .rsD || r.overlap == .agFrsD))
      then [.quantBoth, .quantDX] else [])

def Route.inference (r : Route) : List Request :=
  if r.boundary && !(r.mp && (r.overlap == .rsF || r.overlap == .rsFagD)) then
    [.inference, .output]
  else [.inference]

def Route.writes (r : Route) : List Write :=
  match r.overlap with
  | .bulkW | .bulkDW | .agFbulkW | .agFbulkDW => [.direct, .fused, .overwrite]
  | _ => [.direct, .delayed, .fused, .delayedFused, .overwrite, .delayedOverwrite]

def Route.switches (r : Route) : List Bool :=
  if r.recipe == .delayed then [false] else [false, true]

def shards : List Sharding := [.off, .manual, .fsdp2]
def biases : List BiasMode := [.absent, .use, .frozen, .returnB, .returnFrozen]
def replays : List Replay := [.off, .reentrant, .nonReentrant]
def returns : List Bool := [false, true]

structure Axes where
  requests : List Request
  batches : List Micro
  writes : List Write
  biases : List BiasMode
  replays : List Replay
  save : List Bool
  compiling : List Bool
  extra : List Bool

structure Block where
  route : Route
  precision : Precision
  sharding : Sharding
  axes : Axes

def Request.needsWeight (r : Request) : Bool :=
  r == .both || r == .dw || r == .quantBoth

def Route.saveOptions (r : Route) (req : List Request) : List (List Request × List Bool) :=
  if r.recipe == .delayed then
    let frozen := req.filter (fun q => !q.needsWeight)
    (req, [false]) :: (if frozen.isEmpty then [] else [(frozen, [true])])
  else [(req, [false, true])]

def blocks : List Block := do
  let r ← routes
  let p ← r.precisions
  let s ← shards
  let (req, replay) ← [(r.requests p, replays), (r.inference, [.off])]
  let (requests, saves) ← r.saveOptions req
  return ⟨r, p, s, ⟨requests, r.batches s, r.writes, biases, replay,
    saves, r.switches, returns⟩⟩

def Block.covers (b : Block) (c : LinearConfig) : Prop :=
  b.route = c.toRoute ∧ b.precision = c.precision ∧ b.sharding = c.sharding ∧
  c.request ∈ b.axes.requests ∧ c.micro ∈ b.axes.batches ∧ c.write ∈ b.axes.writes ∧
  c.bias ∈ b.axes.biases ∧ c.replay ∈ b.axes.replays ∧ c.save ∈ b.axes.save ∧
  c.compiling ∈ b.axes.compiling ∧ c.extra ∈ b.axes.extra

def ValidConfig (c : LinearConfig) : Prop := ∃ b ∈ blocks, b.covers c

structure CompileFlags where
  debug : Bool
  distributed : Bool
  quantized : Bool
  manual : Bool
  hasBias : Bool
  dx : Bool
  dw : Bool
  db : Bool
  output : Bool
  grad : Bool
  offload : Bool
  store : Bool
  delay : Bool
  fuse : Bool
  fp8 : Bool
  extra : Bool
  fp8Grad : Bool
  quantDX : Bool
  skip : Bool
  rs : Bool
  bulk : Bool
  mp : Bool
  unregistered : Bool

end ParallelLinear
