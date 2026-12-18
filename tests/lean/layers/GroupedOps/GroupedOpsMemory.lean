-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsMemory

namespace GroupedOpsMemory
open LayerMemory

def expected (m : Mode) (bias scaled dw db fuse : Bool) : Plan :=
  let fresh := dw && !fuse
  let scale := bias && scaled
  match m with
  | .batch =>
    ⟨false, false, bias, false, false, false, false, false, false, fresh, dw, bias && db⟩
  | .legacy =>
    ⟨false, false, false, scale, bias, scale, bias, scale, fresh, fresh, dw, false⟩
  | .graph =>
    ⟨true, bias, false, false, false, scale, bias, scale, false, fresh, dw, false⟩
  | .packed =>
    ⟨true, false, false, false, false, false, bias, scale, false, fresh, dw, false⟩

theorem allocations (m : Mode) (bias scaled dw db fuse : Bool) :
    extracted m bias scaled dw db fuse = expected m bias scaled dw db fuse := by
  cases m <;> cases bias <;> cases scaled <;> cases dw <;> cases db <;> cases fuse <;> rfl

structure Shape where
  groups : Nat
  rows : Nat
  largest : Nat
  input : Nat
  output : Nat

def Shape.x (d : Shape) := 2 * d.rows * d.input
def Shape.y (d : Shape) := 2 * d.rows * d.output
def Shape.w (d : Shape) := 2 * d.groups * d.output * d.input
def Shape.b (d : Shape) := 2 * d.groups * d.output
def Shape.scales (d : Shape) := 4 * d.rows

def entry (other : Nat) (m : Mode) (d : Shape) (bias scaled fuse : Bool) :=
  other + d.x + d.w + (if fuse then d.w else 0) + (if bias then d.b else 0) +
    (match m with
     | .batch => 0
     | _ => 8 * d.groups + (if bias && scaled then d.scales else 0))

def bulkOffsets (g : Nat) :=
  let align := fun (n : Nat) => (n + 15) / 16 * 16
  let offsets := 8 * (g + 1)
  align (4 * g) + 2 * align offsets + offsets + 16

structure Scratch where
  metadata : Nat
  fwd : Nat
  dx : Nat
  dw : Nat
  reduction : Nat

structure Costs where
  x : Nat
  y : Nat
  metadata : Nat
  metadataTmp : Nat
  pack : Nat
  fwdTmp : Nat
  post : Nat
  offsets : Nat
  scan : Nat
  localBias : Nat
  reduceTmp : Nat
  scales : Nat
  cast : Nat
  early : Nat
  dxTmp : Nat
  late : Nat
  dwTmp : Nat
  db : Nat
  dbTmp : Nat

def costs (d : Shape) (k : Scratch) (p : Plan) : Costs where
  x := d.x
  y := d.y
  metadata := if p.metadata then bulkOffsets d.groups else 0
  metadataTmp := if p.metadata then k.metadata else 0
  pack := if p.packForward then d.b else 0
  fwdTmp := k.fwd
  post := if p.batchAdd then d.y else if p.scaleAdd then 4 * d.largest * d.output else 0
  offsets := if p.offsets then 8 * (d.groups + 1) else 0
  scan := if p.offsets then 8 * d.groups else 0
  localBias := (if p.packBackward then d.b else 0) + (if p.reduce then 2 * d.b else 0)
  reduceTmp := if p.reduce then k.reduction else 0
  scales := if p.dscale then d.scales else 0
  cast := if p.reduce then d.b else 0
  early := if p.early then d.w else 0
  dxTmp := k.dx
  late := if p.fresh && !p.early then d.w else 0
  dwTmp := if p.wgrad then k.dw else 0
  db := if p.batchSum then d.b else 0
  dbTmp := if p.batchSum then k.reduction else 0

def forward (c : Costs) : List Step :=
  [⟨c.metadata, c.metadataTmp, 0⟩,
   ⟨c.y + c.pack, c.fwdTmp, c.pack⟩,
   ⟨c.post, 0, c.post⟩]

def backward (c : Costs) : List Step :=
  [⟨c.offsets, c.scan, 0⟩,
   ⟨c.localBias + c.scales, c.reduceTmp, 0⟩,
   ⟨c.cast + c.early, 0, 0⟩,
   ⟨c.x, c.dxTmp, 0⟩,
   ⟨c.late, c.dwTmp, 0⟩,
   ⟨c.db, c.dbTmp, 0⟩,
   ⟨0, 0, c.metadata + c.offsets + c.localBias⟩]

def forwardExtra (c : Costs) :=
  c.metadata + max c.metadataTmp (c.y + max (c.pack + c.fwdTmp) c.post)

def backwardExtra (c : Costs) :=
  let gemms := c.early + c.x + max c.dxTmp (c.late + max c.dwTmp (c.db + c.dbTmp))
  c.offsets + max c.scan (c.localBias + c.scales + max c.reduceTmp (c.cast + gemms))

structure Bound (base : Nat) (c : Costs) (fwd bwd : List Step) : Prop where
  fwdValid : valid base fwd
  fwdPeak : peak base fwd = base + forwardExtra c
  retained : endLive base fwd = base + c.y + c.metadata
  bwdValid : valid (endLive base fwd + c.y) bwd
  bwdPeak : peak (endLive base fwd + c.y) bwd =
    endLive base fwd + c.y + backwardExtra c
  released : endLive (endLive base fwd + c.y) bwd =
    base + 2 * c.y + c.x + c.scales + c.cast + c.early + c.late + c.db

private theorem schedule (base : Nat) (c : Costs) :
    Bound base c (forward c) (backward c) := by
  constructor <;> simp [forward, backward, valid, peak, endLive, forwardExtra, backwardExtra] <;> omega

theorem linear_memory (other : Nat) (m : Mode) (d : Shape) (k : Scratch)
    (bias scaled dw db fuse : Bool) :
    let c := costs d k (extracted m bias scaled dw db fuse)
    Bound (entry other m d bias scaled fuse) (costs d k (expected m bias scaled dw db fuse))
      (forward c) (backward c) := by
  rw [allocations]
  exact schedule ..

private theorem reuse (c : Costs) :
    let reused := { c with early := 0, late := 0 }
    backwardExtra reused ≤ backwardExtra c ∧
      backwardExtra c ≤ backwardExtra reused + (c.early + c.late) := by
  simp only [backwardExtra]
  omega

theorem main_grad (m : Mode) (d : Shape) (k : Scratch) (bias scaled db : Bool) :
    let plain := costs d k (extracted m bias scaled true db false)
    let fused := costs d k (extracted m bias scaled true db true)
    plain.early + plain.late = d.w ∧ fused.early + fused.late = 0 ∧
      backwardExtra fused ≤ backwardExtra plain ∧ backwardExtra plain ≤ backwardExtra fused + d.w := by
  rw [allocations, allocations]
  let c := costs d k (expected m bias scaled true db false)
  have size : c.early + c.late = d.w := by cases m <;> simp [c, costs, expected]
  have h := reuse c
  dsimp only at h
  rw [size] at h
  refine ⟨size, ?_, ?_⟩
  · cases m <;> rfl
  · cases m <;> exact h

#print axioms allocations
#print axioms linear_memory
#print axioms main_grad

end GroupedOpsMemory
