-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDeltaMemory

namespace DeltaMemory
open LayerMemory

structure Shape where
  batch : Nat
  tokens : Nat
  heads : Nat
  key : Nat
  value : Nat
  house : Nat
  initial : Bool
  amplitude : Bool
  bias : Bool

structure Native where
  save : Nat
  training : Nat
  noGrad : Nat
  backward : Nat

def Shape.state (d : Shape) := 4 * d.batch * d.heads * d.value * d.key
def Shape.output (d : Shape) := 2 * d.tokens * d.heads * d.value

def operand (v : Variant) (d : Shape) : Arg → Nat :=
  let n := d.tokens * d.heads
  let h := match v with | .gdp => d.house | _ => 1
  fun
  | .query_layer => 2 * n * d.key
  | .key_layer => 2 * n * h * d.key
  | .value_layer => d.output * h
  | .g => 4 * n * (match v with | .kda | .gdn2 => d.key | _ => 1)
  | .beta => match v with | .gdn2 => 2 * n * d.key | _ => 4 * n * h
  | .w => d.output

def inputs (v : Variant) : List Arg :=
  [.query_layer, .key_layer, .value_layer, .g, .beta] ++
    (match v with | .gdn2 => [.w] | _ => [])

def gradients (v : Variant) (d : Shape) : Nat :=
  let gates := match v with
    | .kda | .gdp =>
      (if d.amplitude then 4 * d.heads else 0) +
      (if d.bias then 4 * d.heads * (match v with | .kda => d.key | _ => 1) else 0)
    | _ => 0
  ((inputs v).map (operand v d)).sum + gates + (if d.initial then d.state else 0)

def entry (other : Nat) (v : Variant) (d : Shape) :=
  other + gradients v d + 4 * (d.batch + 1)

def expected (v : Variant) (l : Layout) (ck final : Bool) : Plan :=
  match l with
  | .sbhd => ⟨inputs v, true, ck, final⟩
  | _ => ⟨[], false, ck, final⟩

theorem layout_copies (v : Variant) (l : Layout) (ck final : Bool) :
    extracted v l ck final = expected v l ck final := by
  cases v <;> cases l <;> cases ck <;> cases final <;> rfl

structure Buffers where
  packed : Nat
  returned : Nat
  reorder : Nat
  grad : Nat

def buffers (v : Variant) (d : Shape) (p : Plan) : Buffers :=
  ⟨(p.copied.map (operand v d)).sum, d.output + (if p.final then d.state else 0),
    if p.restoreCopy then d.output else 0, gradients v d⟩

def run (b : Buffers) (k : Native) (noGrad : Bool) : List Step :=
  [⟨b.packed, 0, 0⟩,
   ⟨b.returned + (if noGrad then 0 else k.save), if noGrad then k.noGrad else k.training,
    if noGrad then b.packed else 0⟩,
   ⟨b.reorder, 0, b.reorder⟩]

def backward (b : Buffers) (k : Native) (ck : Bool) : List Step :=
  (if ck then run b k false else []) ++
    [⟨b.grad, k.backward + b.reorder,
      b.packed + k.save + (if ck then b.returned else 0)⟩]

def retained (b : Buffers) (k : Native) (ck : Bool) :=
  if ck then 0 else b.packed + k.save

def forwardExtra (b : Buffers) (k : Native) (ck : Bool) :=
  b.returned + (if ck then max (b.packed + k.noGrad) b.reorder
    else b.packed + k.save + max k.training b.reorder)

def backwardExtra (b : Buffers) (k : Native) (ck : Bool) :=
  let gradCall := b.grad + k.backward + b.reorder
  if ck then b.returned + b.packed + k.save + max k.training gradCall else gradCall

structure Bound (base : Nat) (b : Buffers) (k : Native) (ck : Bool)
    (fwd bwd : List Step) : Prop where
  fwdValid : valid base fwd
  fwdPeak : peak base fwd = base + forwardExtra b k ck
  live : endLive base fwd = base + b.returned + retained b k ck
  bwdValid : valid (endLive base fwd + b.returned) bwd
  bwdPeak : peak (endLive base fwd + b.returned) bwd =
    endLive base fwd + b.returned + backwardExtra b k ck
  released : endLive (endLive base fwd + b.returned) bwd = base + 2 * b.returned + b.grad

private theorem schedule (base : Nat) (b : Buffers) (k : Native) (ck : Bool) :
    Bound base b k ck (run b k ck) (backward b k ck) := by
  cases ck <;> constructor <;>
    simp [run, backward, valid, peak, endLive, forwardExtra, backwardExtra, retained] <;> omega

theorem attention_memory (other : Nat) (v : Variant) (l : Layout) (d : Shape)
    (k : Native) (ck final : Bool) :
    let actual := extracted v l ck final
    let b := buffers v d actual
    Bound (entry other v d) (buffers v d (expected v l ck final)) k ck
      (run b k actual.checkpoint) (backward b k actual.checkpoint) := by
  rw [layout_copies]
  cases l <;> exact schedule ..

theorem checkpoint_tradeoff (base : Nat) (b : Buffers) (k : Native)
    (workspace : k.noGrad ≤ k.training) :
    let direct := endLive base (run b k false)
    let checked := endLive base (run b k true)
    direct = checked + b.packed + k.save ∧
    peak base (run b k true) ≤ peak base (run b k false) ∧
    peak (direct + b.returned) (backward b k false) + b.returned ≤
      peak (checked + b.returned) (backward b k true) := by
  have h := schedule base b k false
  have hc := schedule base b k true
  dsimp only
  rw [h.bwdPeak, hc.bwdPeak, h.live, hc.live, h.fwdPeak, hc.fwdPeak]
  simp [retained, forwardExtra, backwardExtra]
  omega

#print axioms layout_copies
#print axioms attention_memory
#print axioms checkpoint_tradeoff

end DeltaMemory
