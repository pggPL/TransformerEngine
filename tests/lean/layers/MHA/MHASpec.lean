-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace MHA

structure Config where
  cross : Bool
  preNorm : Bool
  returnNorm : Bool
  returnBias : Bool
  qkNorm : Bool
  rotary : Bool
  normFirst : Bool

structure Inputs (T : Type) where
  hidden : T
  encoder : T
  qPos : T
  kPos : T

inductive Output (T : Type) where
  | single (y : T)
  | tuple (items : List T)

structure Modules (T : Type) where
  qkv : T → T × T × T
  normQKV : T → (T × T × T) × T
  query : T → T
  normQuery : T → T × T
  kv : T → T × T
  qNorm : T → T
  kNorm : T → T
  rope : T → T → T
  attend : T → T → T → T
  project : T → T
  projectWithBias : T → T × T

structure Spec (T : Type) where
  norm : T → T
  q : T → T
  k : T → T
  v : T → T
  qNorm : T → T
  kNorm : T → T
  rotate : T → T → T
  dpa : T → T → T → T
  out : T → T
  bias : T
  add : T → T → T

variable {T : Type}

structure Projections (m : Modules T) (s : Spec T) : Prop where
  qkv (x : T) : m.qkv x = (s.q x, s.k x, s.v x)
  normQKV (x : T) :
    m.normQKV x = ((s.q (s.norm x), s.k (s.norm x), s.v (s.norm x)), s.norm x)
  query (x : T) : m.query x = s.q x
  normQuery (x : T) : m.normQuery x = (s.q (s.norm x), s.norm x)
  kv (x : T) : m.kv x = (s.k x, s.v x)
  qNorm (x : T) : m.qNorm x = s.qNorm x
  kNorm (x : T) : m.kNorm x = s.kNorm x
  rope (x p : T) : m.rope x p = s.rotate x p
  project (x : T) : m.project x = s.add (s.out x) s.bias
  projectWithBias (x : T) : m.projectWithBias x = (s.out x, s.bias)

structure Contracts (m : Modules T) (s : Spec T) : Prop extends Projections m s where
  attend (q k v : T) : m.attend q k v = s.dpa q k v

def prepare (s : Spec T) (c : Config) (norm : T → T) (x pos : T) : T :=
  let n := if c.qkNorm then norm else id
  let r := if c.rotary then fun t => s.rotate t pos else id
  if c.normFirst then r (n x) else n (r x)

def operands (s : Spec T) (c : Config) (a : Inputs T) : T × T × T :=
  let x := if c.preNorm then s.norm a.hidden else a.hidden
  let source := if c.cross then a.encoder else x
  let q := prepare s c s.qNorm (s.q x) a.qPos
  let k := prepare s c s.kNorm (s.k source) a.kPos
  (q, k, s.v source)

def output (s : Spec T) (c : Config) (a : Inputs T) (ctx : T) : Output T :=
  let z := s.out ctx
  let y := if c.returnBias then z else s.add z s.bias
  let extras := (if c.returnBias then [s.bias] else []) ++
                (if c.preNorm && c.returnNorm then [s.norm a.hidden] else [])
  match extras with
  | [] => .single y
  | _ => .tuple (y :: extras)

def reference (s : Spec T) (c : Config) (a : Inputs T) : Output T :=
  let (q, k, v) := operands s c a
  output s c a (s.dpa q k v)

end MHA
