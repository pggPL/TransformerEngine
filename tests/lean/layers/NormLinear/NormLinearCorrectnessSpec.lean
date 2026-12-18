-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormLinear
import NormCorrectnessSupport

namespace NormLinearChecked
open NormLinear TELinear Joint NormMeta LinearState

structure Dims where
  m : ℕ
  k : ℕ
  n : ℕ

structure Profile where
  trainB : Bool
  x32 : Bool
  w32 : Bool
  rms : Bool
  fp8 : Bool
  nonTN : Bool
  train : Bool
  dx : Bool
  dw : Bool
  bias : Bool
  returnNorm : Bool
  cache : Bool
  first : Bool
  present : Bool
  override : Bool
  dequant : Bool

structure Admission where
  train : Bool
  dx : Bool
  fp8 : Bool
  fuse : Bool
  delay : Bool
  returnInput : Bool
  quantOut : Bool
  quantIn : Bool
  skip : Bool
  «opaque» : Bool
  offload : Bool
  manual : Bool

def supported (c : Admission) : Bool :=
  !c.manual && !c.offload && !c.delay && !c.fuse &&
  !(c.train && (c.quantOut || (c.dx && (c.returnInput || (c.fp8 && c.quantIn))))) &&
  (!c.fp8 || (c.opaque && !c.skip))

def bf (shape : List Nat) := plain (dense shape) "bf16" "gpu"

def fp (type role : String) (m k : Nat) (row col : Bool) :=
  quantized (dense [m,k]) type "gpu" role
    ((if row then [leaf "_data" (dense [m,k]) "u8" "gpu"] else []) ++
     (if col then [leaf "_transpose" (dense [k,m]) "u8" "gpu"] else []) ++
     [leaf "_scale_inv" (dense [1]) "fp32" "gpu"])

def metadata (c : Profile) (d : Dims) (logical : String) : List Slot :=
  let stat := plain (dense [d.m]) "fp32" "gpu"
  let weight := fp logical "weight" d.n d.k true (c.train && !c.override && !c.nonTN)
  let reuse := c.present && !c.first
  let work := if c.fp8 && c.cache && !reuse then weight else none
  let wt := if !c.fp8 then (if c.w32 then bf [d.n,d.k] else ref "weight")
            else if !c.cache then weight
            else ref (if reuse then "weight_workspace" else "new_weight_workspace")
  let transpose := c.dw && !c.override && !c.nonTN
  let z := if c.fp8 && !(c.override && !c.dequant) then
             if c.dw || c.returnNorm then fp "bf16" "input" d.m d.k (!transpose) transpose else none
           else if c.returnNorm then ref "ln_out"
           else if c.dw || (c.fp8 && c.override && !c.dequant) then bf [d.m,d.k] else none
  let bias := if c.w32 then bf [d.n] else ref "bias"
  let gamma := if c.w32 then bf [d.k] else ref "ln_weight"
  let x := if c.x32 then bf [d.m,d.k] else ref "inp"
  let saved := [x, wt, ref "weight", if c.bias then bias else none,
                gamma, z, if c.rms then none else stat, stat]
  let grads := [if c.dx then bf [d.m,d.k] else none, bf [d.k],
                if c.rms then none else bf [d.k], if c.dw then bf [d.n,d.k] else none,
                if c.bias && (c.dw || (c.fp8 && !c.override)) then bf [d.n] else none]
  [bf [d.m,d.n], if c.returnNorm then bf [d.m,d.k] else none, work] ++
    (if c.train then saved ++ saved ++ grads else List.replicate 21 none)

def mismatch (c : Profile) : Bool :=
  c.fp8 && c.w32 && (if c.cache then c.first || !c.present else c.train)

structure Train extends Flags where
  fp8 : Bool
  fuse : Bool
  delay : Bool
  overwrite : Bool
  first : Bool
  later : Bool

structure Quant (m n k : ℕ) where
  input : Mat m k → Mat m k
  weight : Mat n k → Mat n k
  grad : Mat m n → Mat m n

@[ext] structure Trace (m n k : ℕ) extends Result m n k where
  lateW : Option (Mat n k)
  lateB : Option (Vec n)
  before : Mat n k
  main : Mat n k
  marked : Bool
  queued : Bool
  workspace : Option (Mat n k)

variable {m n k : ℕ}

def fault (c : Train) := !c.fp8 && missingBias c.toFlags

def training (u : Norm m k) (q : Quant m n k) (c : Train) (a : Inputs m n k)
    (old : Mat n k) : Trace m n k :=
  let z := (norm u c.toFlags a).y
  let x := if c.fp8 then q.input z else z
  let w := if c.fp8 then q.weight a.w else a.w
  let g := if c.fp8 then q.grad a.g else a.g
  let p := pull u c.toFlags a (dX g w + if c.returnNorm then a.gn else 0)
  let dw := dW g x
  let db := if c.returnB then a.gb else TELinear.db a.g
  let late := c.delay && c.dw
  let lateB := late && !c.fp8 && !c.returnB
  let main := if c.fuse && c.dw then
                if c.first || c.overwrite then dw else old + dw
              else old
  { y := forward x w (if c.bias && !c.returnB then a.b else 0)
    returnedNorm := chose c.returnNorm z
    returnedInput := chose c.returnInput a.x
    returnedB := chose (c.bias && c.returnB) a.b
    dx := chose c.dx (p.dx + if c.returnInput then a.gx else 0)
    dgamma := p.dgamma
    dbeta := chose (!c.rms) p.dbeta
    dw := chose (c.dw && !c.fuse && !c.delay) dw
    bias := chose (c.bias && c.trainB && !lateB) db
    lateW := chose (late && !c.fuse) dw
    lateB := chose (lateB && c.bias && c.trainB) db
    before := if late then old else main
    main := main
    marked := c.fuse && c.dw
    queued := late
    workspace := chose ((c.first || c.later) && c.fp8) w }

end NormLinearChecked

namespace NormLinearChecked.Parallel
open TELinear Joint

structure Config where
  rms : Bool
  returnNorm : Bool
  gathered : Bool
  dx : Bool
  dw : Bool

abbrev Rank (p m k : Nat) := Fin p → Mat m k
abbrev Order (p m : Nat) := (Fin p × Fin m) ≃ Fin (m*p)

structure Inputs (p m n k r : Nat) where
  order : Order p m
  z : Rank p m k
  w : Rank p n k
  g : Rank p r n
  h : Rank p m k
  total : Rank p r k
  pull : Rank p m k → Rank p m k

@[ext] structure Result (p m n k r : Nat) where
  y : Rank p r n
  localNorm : Option (Rank p m k)
  globalNorm : Option (Rank p r k)
  dz : Rank p m k
  dx : Rank p m k
  dw : Rank p n k

variable {p m n k r : Nat}

def gather (e : Order p m) (x : Rank p m k) : Rank p (m*p) k :=
  fun _ i => x (e.symm i).1 (e.symm i).2

def scatter (e : Order p m) (x : Rank p (m*p) k) : Rank p m k :=
  fun i j => ∑ v, x v (e (i,j))

def reduceAll (x : Rank p m k) : Rank p m k := fun _ => ∑ v, x v

def project (t : Tex n k) (w : Rank p n k) (z : Rank p r k) : Rank p r n :=
  fun i => t.tn (w i) (z i) none

def inputGrad (t : Tex n k) (w : Rank p n k) (g : Rank p r n) : Rank p r k :=
  fun i => t.nn (w i) (g i) none

def weightGrad (t : Tex n k) (z : Rank p r k) (g : Rank p r n) : Rank p n k :=
  fun i => t.nt (z i) (g i)

end NormLinearChecked.Parallel
