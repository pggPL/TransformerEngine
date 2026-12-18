-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata

namespace DPAProof

inductive DType where
  | bf16 | fp16 | fp32 | int32 | int64

structure Dims where
  sq : Nat
  sk : Nat
  h : Nat
  hg : Nat
  tq : Nat
  tk : Nat
  dk : Nat
  dv : Nat
  dtype : DType
  device : Nat

structure Flags where
  bias : Bool
  offset : Bool
  maximum : Bool
  ragged : Bool
  dropout : Bool

structure Meta where
  shape : List Nat
  strides : List Nat
  dtype : DType
  device : Nat

def dense (shape : List Nat) (dtype : DType) (device : Nat) : Meta :=
  ⟨shape, LinearMeta.contiguousStrides shape, dtype, device⟩

inductive Format where
  | bshd | sbhd | thd
  deriving BEq

inductive Packing where
  | plain | qkv | qkvHead | kv | kvHead
  deriving BEq

abbrev Layout := Format × Packing

def axes (s t : Nat) : Format → List Nat
  | .bshd => [2, s]
  | .sbhd => [s, 2]
  | .thd => [t]

def expected (d : Dims) (c : Flags) (l : Layout) : List (Option Meta) :=
  let t := fun s dt => some (dense s dt d.device)
  let val := fun s => t s d.dtype
  let fmt := l.1
  let pack := l.2
  let all := pack == .qkv || pack == .qkvHead
  let plain := pack == .plain
  let before := pack == .qkv || pack == .kv
  let width := if plain then d.dv else d.dk
  let qa := axes d.sq d.tq fmt
  let ka := axes d.sk d.tk fmt
  let q := if all then none else val (qa ++ [d.h, d.dk])
  let k := if plain then val (ka ++ [d.hg, d.dk]) else none
  let v := if plain then val (ka ++ [d.hg, width]) else none
  let packed := fun a n h => val (a ++ (if before then [n, h, d.dk] else [h, n, d.dk]))
  let qkv := if all then packed qa 3 d.h else none
  let kv := if all || plain then none else packed ka 2 d.hg
  let y := val (qa ++ [d.h, width])
  let maxLogit := if fmt == .thd then none else if c.maximum then val [d.h] else none
  let cu := t [3] .int32
  let pad := if fmt == .thd then cu else none
  let stats := if fmt == .thd && c.ragged then t [d.tq, d.h, 1] .fp32
    else t [2, d.h, d.sq, 1] .fp32
  let rng := t [2] .int64
  let bias := if c.bias then val [1, d.h, d.sq, if all then d.sq else d.sk] else none
  let offset := if c.offset then t [1, d.h, 1, 1] .fp32 else none
  let aux := List.replicate 10 none ++ [stats, rng, none, none]
  let saved := [none, none, none, none, q, k, v, y, cu, cu, pad, pad,
                stats, rng, bias, offset, qkv, kv]
  let grads := [q, k, v, bias, offset, qkv, kv]
  [y, maxLogit] ++ aux ++ saved ++ grads ++ [val (qa ++ [d.h * width]), maxLogit]

structure Args (T : Type) where
  q : T
  k : T
  v : T
  bias : T
  offset : T

structure Native (T : Type) where
  run : Args T → T
  pull : Args T → T → T → Args T

structure Result (T : Type) where
  out : T
  dx : Args T

end DPAProof
