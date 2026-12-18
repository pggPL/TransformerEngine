-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Sparse.Admission

structure Request where
  kind : String
  layout : String
  head : Nat
  rope : Nat
  hidden : Nat
  qRank : Nat
  window : Nat
  ratio : Nat
  groups : Nat
  outRank : Nat
  indexHeads : Nat
  topK : Nat
  fp8 : Bool
  context : Bool
  rank : Nat
  last : Nat
  batch : Nat
  seq : Nat
  tokens : Nat
  hasCu : Bool
  hasMax : Bool
  cuTensor : Bool
  cuInt32 : Bool
  cuRank : Nat
  cuDense : Bool
  cuDevice : Bool
  maxInt : Bool

def Request.csa (c : Request) := c.kind = "compressed_sparse_attention"
abbrev Request.packed (c : Request) := c.layout = "thd"

def Constructor (c : Request) : Prop :=
  (c.csa ∨ c.kind = "heavily_compressed_attention") ∧
  (c.layout = "sbhd" ∨ c.layout = "bshd" ∨ c.packed) ∧ c.head = 512 ∧
  4 ≤ c.rope ∧ (c.rope &&& (c.rope - 1)) = 0 ∧ c.rope ≤ c.head ∧
  0 < c.hidden ∧ 0 < c.qRank ∧ 0 < c.window ∧ 0 < c.ratio ∧
  0 < c.groups ∧ 0 < c.outRank ∧ (64 * c.head) % c.groups = 0 ∧
  (c.csa → (c.indexHeads = 32 ∨ c.indexHeads = 64) ∧ 0 < c.topK ∧ c.rope ≤ 128)

def Packed (c : Request) : Prop :=
  c.hasCu ∧ c.cuTensor ∧ c.cuInt32 ∧ c.cuRank = 1 ∧ 0 < c.batch ∧
  c.cuDense ∧ c.cuDevice ∧ c.hasMax ∧ c.maxInt ∧
  c.ratio ≤ c.seq ∧ c.ratio ≤ c.tokens

def ValidConfig (c : Request) : Prop :=
  Constructor c ∧ c.last = c.hidden ∧ c.fp8 = false ∧
  (c.context → c.csa ∧ c.batch = 1) ∧
  (if c.packed then c.rank = 2 ∧ Packed c
   else c.rank = 3 ∧ c.hasCu = false ∧ c.hasMax = false ∧ c.ratio ≤ c.seq)

end Sparse.Admission
