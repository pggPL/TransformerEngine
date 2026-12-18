-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Sparse

namespace Sparse.Check

structure Call where
  forward : List String
  saved : List String
  backward : List String

abbrev Triple (V : Type) := V × V × V

inductive Op where
  | linear (name : String)
  | split (offset width : Nat)
  | norm (name : String)
  | view (shape : List Int)
  | transpose | cast | grouped | cat | mask
  | compress (ratio : Nat) (overlap : Bool) (rows : Nat)
  | rotary (inplace : Bool)
  | attend (window ratio : Nat) (bound : Option Nat)
  | select (k ratio seq bound scale : Nat)

inductive Expr where
  | fixed (name : String)
  | leaf (index : Bool) (name : String)
  | detached (x : Expr)
  | withData (x data : Expr)
  | op (k : Op) (a b c : Expr)

def nilArg := Expr.fixed ""
def weight (tag name : String) : Expr :=
  .leaf (name == "index" || name == "indexQ") (tag ++ "/" ++ name)

def inplaceQ : Expr → Bool
  | .op (.norm "head") _ _ _ => true
  | _ => false

def graph : Ops Expr where
  project name x := .op (.linear name) x (weight "linear" name) nilArg
  split x widths i := .op (.split (widths.take i).sum (widths[i]?.getD 0)) x nilArg nilArg
  norm name x := .op (.norm name) x (if name == "head" then nilArg else weight "norm" name) nilArg
  view x shape := .op (.view shape) x nilArg nilArg
  transpose x := .op .transpose x nilArg nilArg
  stop := .detached
  float x := .op .cast x nilArg nilArg
  param := weight "param"
  uniform _ _ := .fixed "uniform"
  packed _ _ := .fixed "packed"
  zeroTail x _ cc := .op .mask x cc nilArg
  compress x y a cu cc r o n := .op (.compress r o n) (.withData x cu) (.withData y cc) a
  rope _ comp sin := .fixed (if comp then (if sin then "sinK" else "cosK")
                            else (if sin then "sin" else "cos"))
  neg _ := .fixed "-sin"
  rotate x cos sin cu := .op (.rotary (inplaceQ x)) (.withData x cu) cos sin
  select q k w _ _ top r s m scale := .detached (.op (.select top r s m scale) q k w)
  attend q kv block sink _ _ w r ids n :=
    .op (.attend w r n) q (.op .cat kv block nilArg) (.withData sink (ids.getD nilArg))
  grouped x w := .op .grouped x w nilArg

def hidden := Expr.leaf false "hidden"
def residual := Expr.leaf false "residual"
def cu := Expr.fixed "cu"
def cc := Expr.fixed "cc"

def compressorRoots (c : Config) (packed weighted overlap : Bool) (width total : Nat) :=
  let (x, w) := pyCompression graph c packed weighted overlap width hidden cu cc total
  x :: w.toList

def indexRoots (c : Config) (packed ctx : Bool) (total : Nat) :=
  let (ids, aux) := pyIndex graph c packed ctx hidden residual cu cc total
  ids :: (match aux with | some (q,k,w) => [q,k,w] | none => [])

def contextRoots : Option (Context Expr) → List Expr
  | none => []
  | some a => [a.indexQ, a.indexK, a.indexW, a.indices, a.attnQ, a.localKV, a.compressedKV, a.sink]

def attentionRoots (c : Config) (layout : Layout) (mode : Mode) :=
  let (y, ctx) := pyAttention graph c layout mode hidden cu
  y :: contextRoots ctx

end Sparse.Check
