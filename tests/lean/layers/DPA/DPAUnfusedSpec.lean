-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Mathlib.Algebra.Group.Defs

namespace Unfused

inductive Port where
  | q | k | v | bias | offset
  deriving DecidableEq

inductive Unary where
  | pack | unpackQ | unpackKV | duplicate | broadcast
  | scale (denom : Nat) | divide (n : Nat) | times (n : Nat) | tanh
  | softmax (scale : Nat) | zeroPads | removeSink | drop

inductive Binary where
  | score | add | sink | mix

inductive Expr where
  | input (p : Port)
  | unary (u : Unary) (a : Expr)
  | binary (b : Binary) (a d : Expr)

structure Flags where
  thd : Bool
  batchFirst : Bool
  grouped : Bool
  scaled : Bool
  pre : Bool
  post : Bool
  cap : Bool
  sink : Bool

def memory (c : Flags) (p : Port) : Expr :=
  let v := if c.thd then Expr.unary .unpackKV (.input p) else .input p
  if c.grouped then .unary .duplicate v else v

def inner (c : Flags) : Expr :=
  let q := if c.thd then Expr.unary .unpackQ (.input .q) else .input .q
  .binary .score q (memory c .k)

def transform (c : Flags) (raw : Expr) : Expr :=
  let z := if c.pre then Expr.binary .add raw (.input .bias) else raw
  let z := Expr.unary (.scale (if c.scaled then 16 else 8)) z
  let limit := if c.scaled then 2 else 4
  let z := if c.cap then Expr.unary (.times limit) (.unary .tanh (.unary (.divide limit) z)) else z
  let z := if c.post && !c.pre then Expr.binary .add z (.input .bias) else z
  if c.sink then .binary .sink z (.unary .broadcast (.input .offset)) else z

def outer (c : Flags) (p : Expr) : Expr :=
  let w := if c.sink then Expr.unary .removeSink p else
    if c.thd then .unary .zeroPads p else p
  .binary .mix (.unary .drop w) (memory c .v)

def attention (c : Flags) : Expr :=
  let z := transform c (inner c)
  let p := Expr.unary (.softmax (if c.scaled then 2 else 1)) z
  let y := outer c p
  if c.thd then .unary .pack y else y

end Unfused
