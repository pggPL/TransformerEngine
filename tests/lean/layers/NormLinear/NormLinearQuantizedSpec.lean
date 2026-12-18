-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormLinearCorrectnessSpec

namespace NormLinearFP8
open NormLinearChecked NormLinear TELinear Joint

structure Batch where
  rms : Bool
  returnNorm : Bool
  returnInput : Bool
  dx : Bool
  dw : Bool
  first : Bool
  later : Bool
  present : Bool
  override : Bool
  dequant : Bool
  compile : Bool
  fuse : Bool
  delay : Bool
  overwrite : Bool

@[ext] structure Output (m n k : ℕ) where
  y : Mat m n
  returnedNorm : Option (Mat m k)
  returnedInput : Option (Mat m k)
  dx : Option (Mat m k)
  dgamma : Vec k
  dbeta : Option (Vec k)
  dw : Option (Mat n k)
  bias : Option (Vec n)
  lateW : Option (Mat n k)
  lateB : Option (Vec n)
  before : Mat n k
  main : Mat n k
  marked : Bool
  queued : Bool
  workspace : Option (Mat n k)
  custom : Bool

variable {m n k : ℕ}

def flags (c : Batch) : Flags :=
  ⟨c.rms, false, false, c.returnNorm, c.returnInput, true, false, true, c.dx, c.dw⟩

def contribution (u : Norm m k) (q : Quant m n k) (c : Batch) (a : Inputs m n k) :=
  let z := (norm u (flags c) a).y
  let g := if c.override then a.g else q.grad a.g
  dW g (if c.override && !c.dequant then z else q.input z)

def reference (u : Norm m k) (q : Quant m n k) (c : Batch) (a : Inputs m n k)
    (old cached : Mat n k) : Output m n k :=
  let z := (norm u (flags c) a).y
  let w := if !c.first && c.later && c.present then cached else q.weight a.w
  let g := if c.override then a.g else q.grad a.g
  let dx := dX g (if c.override && !c.dequant then a.w else w)
  let p := pull u (flags c) a (dx + if c.returnNorm then a.gn else 0)
  let dw := contribution u q c a
  let late := c.delay && c.dw
  let lateB := late && c.override
  let main := if c.fuse && c.dw then
                if c.first || c.overwrite then dw else old + dw
              else old
  { y := forward (q.input z) w a.b
    returnedNorm := chose c.returnNorm z
    returnedInput := chose c.returnInput a.x
    dx := chose c.dx (p.dx + if c.returnInput then a.gx else 0)
    dgamma := p.dgamma
    dbeta := chose (!c.rms) p.dbeta
    dw := chose (c.dw && !c.fuse && !c.delay) dw
    bias := chose (!lateB) (db a.g)
    lateW := chose (late && !c.fuse) dw
    lateB := chose lateB (db a.g)
    before := if late then old else main
    main := main
    marked := c.fuse && c.dw
    queued := late
    workspace := chose (c.first || c.later) w
    custom := c.compile && !c.fuse && !c.delay && !(c.returnInput && c.dx) }

def missing (c : Batch) := c.override && !c.dw

end NormLinearFP8
