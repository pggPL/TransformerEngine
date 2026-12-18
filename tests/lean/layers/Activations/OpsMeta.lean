-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata

namespace OpsMeta
open LinearMeta

inductive Axis where
  | full | half | rows | expanded | packed

inductive Origin where
  | input | extra | incoming | fresh

structure Info where
  axis : Axis
  dtype : DType
  device : Nat
  origin : Origin

def Info.tensor (d : Dims) (m : Info) : Slot :=
  let rows := d.s :: d.mid
  let shape := match m.axis with
    | .full => rows ++ [d.k]
    | .half => rows ++ [d.k / 2]
    | .rows => rows
    | .expanded => rows ++ [1]
    | .packed => [rows.prod * d.k / 8]
  .plain (dense shape) m.dtype m.device

def Info.fresh (m : Info) := {m with origin := Origin.fresh}

inductive Unary where
  | element | reduce | expand | packedMask

inductive Binary where
  | multiply | native | gated | dropoutGrad

inductive Expr where
  | x | r | dy
  | one (op : Unary) (v : Expr)
  | two (op : Binary) (v w : Expr)
  | scaledGrad (scale : Bool) (g v w : Expr)

structure Ops (T : Type) where
  one : Unary → T → T
  two : Binary → T → T → T
  scaledGrad : Bool → T → T → T → T

def reference : Ops Info where
  one u x := match u with
    | .element => x.fresh
    | .reduce => {x.fresh with axis := .rows}
    | .expand => {x with axis := .expanded}
    | .packedMask => ⟨.packed, .u8, x.device, .fresh⟩
  two b x _ := match b with
    | .gated => {x.fresh with axis := .half}
    | _ => x.fresh
  scaledGrad scale _ x r := if scale then r.fresh else x.fresh

variable {T : Type}

structure Contracts (p : Ops T) (view : T → Info) : Prop where
  one : ∀ op x, view (p.one op x) = reference.one op (view x)
  two : ∀ op x y, view (p.two op x y) = reference.two op (view x) (view y)
  grad : ∀ flag dy x r, view (p.scaledGrad flag dy x r) =
    reference.scaledGrad flag (view dy) (view x) (view r)

def eval (p : Ops T) (x r dy : T) : Expr → T
  | .x => x
  | .r => r
  | .dy => dy
  | .one u a => p.one u (eval p x r dy a)
  | .two b a c => p.two b (eval p x r dy a) (eval p x r dy c)
  | .scaledGrad f g a c => p.scaledGrad f (eval p x r dy g) (eval p x r dy a) (eval p x r dy c)

abbrev Trace := List (Option Expr)

def run (p : Ops T) (view : T → Info) (x r dy : T) (ts : Trace) :=
  ts.map (Option.map (view ∘ eval p x r dy))

theorem compose {p : Ops T} {view : T → Info} (h : Contracts p view) (x r dy : T) (ts : Trace) :
    run p view x r dy ts = run reference id (view x) (view r) (view dy) ts := by
  have node (a : Expr) : view (eval p x r dy a) =
      eval reference (view x) (view r) (view dy) a := by
    induction a <;> simp_all only [eval, h.one, h.two, h.grad]
  unfold run
  exact congrArg (fun f => ts.map (Option.map f)) (funext node)

#print axioms compose
end OpsMeta
