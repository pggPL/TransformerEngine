-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import SparseAdmissionSpec

namespace Sparse.Construction
open Sparse.Admission

structure Compressor where
  projection : Nat × Nat
  ape : List Nat
  norm : Nat
  projected : Nat
  weights : Nat
  ratio : Nat
  overlap : Bool

structure Indexer where
  keys : Compressor
  query : Nat × Nat
  width : Nat
  heads : Nat
  topK : Nat
  ratio : Nat

structure Attention where
  down : Nat × Nat
  up : Nat × Nat
  qNorm : Nat
  kvNorm : Nat
  keys : Compressor
  indexer : Option Indexer
  grouped : Nat × Nat
  output : Nat × Nat
  sinks : List Nat
  window : Nat
  rope : Option (Nat × Nat × Option Nat)
  hidden : Nat
  qRank : Nat
  head : Nat
  ropeDim : Nat
  ratio : Nat
  groups : Nat
  outRank : Nat
  isCSA : Bool
  layout : String

def compression (hidden width ratio weights : Nat) (overlap : Bool) : Compressor :=
  let w := if overlap then width + width else width
  ⟨(hidden, w + w + weights), [ratio,w], width, w, weights, ratio, overlap⟩

def selection (hidden qRank head heads topK ratio : Nat) : Indexer :=
  ⟨compression hidden head ratio heads true, (qRank,head * heads), head, heads, topK, ratio⟩

def attention (c : Request) (custom : Bool) (initial : Option Nat) : Attention :=
  let csa := c.kind == "compressed_sparse_attention"
  let keys := compression c.hidden c.head c.ratio 0 csa
  let idx := selection c.hidden c.qRank 128 c.indexHeads c.topK c.ratio
  let channels := 64 * c.head
  let middle := c.groups * c.outRank
  ⟨(c.hidden, c.qRank + c.head), (c.qRank,channels), c.qRank, c.head, keys,
    if csa then some idx else none, (channels / c.groups, middle), (middle,c.hidden), [64],
    c.window, if custom then none else some (c.ratio,c.rope,initial), c.hidden, c.qRank,
    c.head, c.rope, c.ratio, c.groups, c.outRank, csa, c.layout⟩

end Sparse.Construction
