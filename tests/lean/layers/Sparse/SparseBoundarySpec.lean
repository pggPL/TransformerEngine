-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Sparse.Boundary

inductive DType where
  | bf16 | fp32 | i32 | other
  deriving DecidableEq

structure Tensor where
  shape : List Nat
  dtype : DType
  device : Nat
  dense : Bool

def Tensor.rows (x : Tensor) := x.shape.head?.getD 0
def Tensor.last (x : Tensor) := x.shape.getLast?.getD 0
def Tensor.axis (x : Tensor) (i : Nat) := x.shape[i]?.getD 0

structure Context where
  cuda : Bool
  major : Nat
  minor : Nat
  cu : Tensor
  cc : Tensor

def Valid (c : Context) (x : Tensor) (bf fp : List Tensor) : Prop :=
  c.cuda ∧ c.major = 10 ∧ (c.minor = 0 ∨ c.minor = 3 ∨ c.minor = 7) ∧
  (∀ t ∈ x :: (bf ++ fp ++ [c.cu, c.cc]), t.dense ∧ t.device = x.device) ∧
  (∀ t ∈ x :: bf, t.dtype = .bf16) ∧ (∀ t ∈ fp, t.dtype = .fp32) ∧
  c.cu.dtype = .i32 ∧ c.cc.dtype = .i32 ∧
  ∃ n, 2 ≤ n ∧ c.cu.shape = [n] ∧ c.cc.shape = [n]

def Compressor (c : Context) (kv score ape : Tensor) (r : Nat) (o : Bool) : Prop :=
  Valid c kv [score] [ape] ∧ 0 < r ∧ kv.shape.length = 2 ∧
  score.shape = kv.shape ∧ ape.shape = [r, kv.last] ∧ (o → kv.last % 2 = 0)

def Indexer (c : Context) (q key w : Tensor) (r k seq cap : Nat) : Prop :=
  Valid c q [key,w] [] ∧ q.shape.length = 3 ∧ (q.axis 1 = 32 ∨ q.axis 1 = 64) ∧
  q.axis 2 = 128 ∧ key.shape.length = 2 ∧ key.axis 1 = 128 ∧
  w.shape = q.shape.take 2 ∧ 0 < r ∧ 0 < k ∧ 0 < seq ∧ 0 < cap

def Attention (c : Context) (q kv block sink : Tensor) (indices : Option Tensor)
    (r window : Nat) (bound : Option Int) : Prop :=
  Valid c q [kv,block] [sink] ∧ q.shape.length = 3 ∧ q.axis 1 = 64 ∧
  (q.last = 512 ∨ q.last = 576) ∧
  kv.shape.length = 2 ∧ block.shape.length = 2 ∧
  q.last = kv.last ∧ q.last = block.last ∧ q.rows = kv.rows ∧
  sink.shape = [64] ∧ 0 < r ∧ 0 < window ∧
  match indices with
  | none => ∃ n, bound = some n ∧ 0 ≤ n
  | some i => i.dtype = .i32 ∧ i.device = q.device ∧ i.shape.length = 2 ∧ i.rows = q.rows

end Sparse.Boundary
