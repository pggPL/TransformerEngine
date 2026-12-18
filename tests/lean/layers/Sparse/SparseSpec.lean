-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Sparse

inductive Layout where
  | bshd | sbhd | thd
  deriving DecidableEq

inductive Mode where
  | hca | csa | aux
  deriving DecidableEq

structure Config where
  batch : Nat
  tokens : Nat
  seq : Nat
  ratio : Nat
  topK : Nat
  heads : Nat
  window : Nat
  qRank : Nat
  groups : Nat
  oRank : Nat

structure Ops (T : Type) where
  project : String → T → T
  split : T → List Nat → Nat → T
  norm : String → T → T
  view : T → List Int → T
  transpose : T → T
  stop : T → T
  float : T → T
  param : String → T
  uniform : Nat → Nat → T
  packed : T → (Nat → Nat) → T
  zeroTail : T → Nat → T → T
  compress : T → T → T → T → T → Nat → Bool → Nat → T
  rope : Nat → Bool → Bool → T
  neg : T → T
  rotate : T → T → T → T → T
  select : T → T → T → T → T → Nat → Nat → Nat → Nat → Nat → T
  attend : T → T → T → T → T → T → Nat → Nat → Option T → Option Nat → T
  grouped : T → T → T

variable {T : Type}

abbrev Projection (T : Type) := String → T → Nat → Nat → T

structure ProjectionContract (o : Ops T) (p : Projection T) : Prop where
  first : ∀ t x a ws, o.split (o.project t x) (a :: ws) 0 = p t x 0 a
  second : ∀ t x a b ws, o.split (o.project t x) (a :: b :: ws) 1 = p t x a b
  third : ∀ t x a b d, o.split (o.project t x) [a, b, d] 2 = p t x (a+b) d

structure Context (T : Type) where
  indexQ : T
  indexK : T
  indexW : T
  indices : T
  attnQ : T
  localKV : T
  compressedKV : T
  sink : T

def Config.leading (c : Config) (packed : Bool) : List Int :=
  if packed then [c.tokens] else [c.batch, c.seq]

def Config.blocks (c : Config) (packed : Bool) (total : Nat) : List Int :=
  if packed then [total] else [c.batch, ↑(c.seq / c.ratio)]

def compression (o : Ops T) (p : Projection T) (c : Config)
    (packed weighted overlap : Bool) (width : Nat) (x cu cc : T) (total : Nat) :=
  let tag := if weighted then "index" else "main"
  let flat := fun t => o.view t [-1, width]
  let kv := flat (p tag x 0 width)
  let gate := flat (p tag x width width)
  let raw := o.compress kv gate (o.float (o.param tag)) cu cc c.ratio overlap total
  let valid := if packed then o.zeroTail raw total cc else raw
  (o.norm tag valid, if weighted then some (p tag x (width+width) c.heads) else none)

def rotate (o : Ops T) (c : Config) (compressed : Bool) (x cu : T) (inverse := false) :=
  let sin := o.rope c.seq compressed true
  o.rotate x (o.rope c.seq compressed false) (if inverse then o.neg sin else sin) cu

def selection (o : Ops T) (p : Projection T) (c : Config)
    (packed : Bool) (x residual cu cc : T) (total : Nat) :=
  let keys := (compression o p c packed true true 256 x cu cc total).1
  let k := o.view (rotate o c true (o.view keys (c.blocks packed total ++ [1,128])) cc) [total,128]
  let q0 := o.view (o.project "indexQ" residual) (c.leading packed ++ [(c.heads : Int),128])
  let q := o.view (rotate o c false q0 cu) [-1,c.heads,128]
  let w := o.view (p "index" x (256+256) c.heads) [-1,c.heads]
  let cap := min c.topK (c.seq / c.ratio)
  let bound := (c.seq + c.ratio - 1) / c.ratio
  let ids := o.select q k w cu cc cap c.ratio c.seq bound (128*c.heads)
  (ids, q, k, w)

def attention (o : Ops T) (p : Projection T) (c : Config)
    (layout : Layout) (mode : Mode) (input prefixes : T) : T × Option (Context T) :=
  let pack := decide (layout = .thd)
  let csa := decide (mode ≠ .hca)
  let swap := if layout = .sbhd then o.transpose else id
  let x := swap input
  let n := c.seq / c.ratio
  let cu := if pack then prefixes else o.uniform c.batch c.seq
  let cc := if pack then o.packed cu (· / c.ratio) else o.uniform c.batch n
  let total := if pack then c.tokens / c.ratio else c.batch * n
  let residual := o.norm "down" (p "qkv" x 0 c.qRank)
  let shape := c.leading pack ++ [64,512]
  let up := o.view (o.project "up" residual) shape
  let q := o.view (rotate o c false (o.norm "head" up) cu) [-1,64,512]
  let raw := o.norm "kv" (p "qkv" x c.qRank 512)
  let kv := o.view (rotate o c false (o.view raw (c.leading pack ++ [1,512])) cu) [-1,512]
  let keys := (compression o p c pack false csa (if csa then 1024 else 512) x cu cc total).1
  let blocks := o.view keys (c.blocks pack total ++ [1,512])
  let compressed := o.view (rotate o c true blocks cc) [total,512]
  let (ids, iq, ik, iw) := selection o p c pack (o.stop x) (o.stop residual) cu cc total
  let sink := o.float (o.param "sink")
  let y := o.attend q kv compressed sink cu cc c.window c.ratio
    (if csa then some ids else none) (if csa then none else some n)
  let z := rotate o c false (o.view y shape) cu true
  let groups := o.view z (c.leading pack ++ [(c.groups : Int),-1])
  let weight := o.view (o.param "out") [c.groups,c.oRank,-1]
  let result := swap (o.project "out" (o.grouped groups weight))
  let ctx := Context.mk iq ik iw ids (o.stop q) (o.stop kv) (o.stop compressed) (o.stop sink)
  (result, if mode = .aux then some ctx else none)

end Sparse
