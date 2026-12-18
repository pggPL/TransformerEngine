-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace MoE.Routing

inductive Recipe where
  | none | mx | other
  deriving DecidableEq

structure Config where
  requested : Bool
  cuda : Bool
  major : Nat
  minor : Nat
  registered : Bool
  bf16 : Bool
  alignment : Nat
  hidden : Nat
  ffn : Nat
  chunk : Nat
  zeroCopy : Bool
  groups : Nat
  experts : Nat
  recipe : Recipe
  e4m3 : Bool
  overrideBwd : Bool
  send : Recipe
  receive : Recipe
  fixed : Bool
  capacity : Nat
  swiglu : Bool
  interleaved : Bool
  stride : Nat
  groupedWeight : Bool
  bias : Bool
  bf16Params : Bool
  quantizedParams : Bool

structure Channels where
  exposeCounts : Bool
  exposeWeights : Bool
  counts : Option Nat
  weights : Option Nat
  first : Option Nat
  second : Option Nat
  activation : Option Nat

def Internal (c : Channels) : Prop :=
  c.exposeCounts = false ∧ c.exposeWeights = false ∧
  ∃ count weight, c.counts = some count ∧ c.weights = some weight ∧
    c.first = some count ∧ c.second = some count ∧ c.activation = some weight

def Ready (c : Config) : Prop :=
  c.requested ∧ c.cuda ∧ c.registered ∧ c.major = 10 ∧
  (c.minor = 0 ∨ c.minor = 3 ∨ c.minor = 7)

def Tile (c : Config) := min 1024 (256 * ((c.hidden / 8 + 31) / 32))

def Chunk (c : Config) : Prop :=
  c.chunk = 0 ∨ (c.chunk ≤ c.hidden ∧ c.chunk % 256 = 0 ∧
    (c.chunk % Tile c = 0 ∨ (c.chunk < Tile c ∧ Tile c % c.chunk = 0)))

def Transport (c : Config) : Prop :=
  (c.recipe = .none ∧ c.send = .none ∧ c.receive = .none ∧ c.quantizedParams = false) ∨
  (c.recipe = .mx ∧ c.e4m3 ∧ c.overrideBwd = false ∧ c.send = .mx ∧ c.receive = .mx ∧
    c.hidden % 512 = 0 ∧ c.ffn % 256 = 0)

def Eligible (c : Config) : Prop :=
  Ready c ∧ c.bf16 ∧ c.alignment = 256 ∧ Chunk c ∧ c.zeroCopy = false ∧
  c.groups = c.experts ∧ Transport c ∧ c.hidden % 256 = 0 ∧
  (c.fixed → c.capacity % 256 = 0) ∧ c.ffn % 64 = 0 ∧ c.swiglu ∧
  (if c.interleaved then c.stride = 32 else c.ffn % 128 = 0) ∧
  c.groupedWeight ∧ c.bias = false ∧ c.bf16Params

structure Window where
  config : Config
  channels : Channels
  weightQuantizers : Bool
  configAgrees : Bool
  sharedBuffer : Bool
  sharded : Bool
  dimensions : Bool
  fc1Input : Nat
  fc2Output : Nat

def ValidWindow (w : Window) : Prop :=
  Eligible w.config ∧ Internal w.channels ∧ w.configAgrees ∧ w.sharedBuffer ∧
  w.sharded = false ∧ w.weightQuantizers ∧ w.dimensions ∧
  w.fc1Input = w.config.hidden ∧ w.fc2Output = w.config.hidden

end MoE.Routing
