-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import OpsMeta
import Fuser
import ExtractedElementwiseCorrectness

namespace BiasMeta
open LinearMeta OpsMeta

theorem metadata (c : Config) (d : Dims) : real c d = fake c d := by rfl

def promoted : Activation → Bias → DType
  | .fp16, .fp16 => .fp16
  | .bf16, .bf16 => .bf16
  | _, _ => .fp32

theorem layout (c : Config) (d : Dims) :
    let rows := if c.vector then [] else d.s :: d.mid
    let dtype := promoted c.activation c.bias
    (fake c d).out = .plain (dense (rows ++ [d.k])) dtype d.device ∧
    (fake c d).db = .plain (dense [d.k]) dtype d.device := by
  rcases c with ⟨a, b, v, _, _, _, _⟩
  cases a <;> cases b <;> cases v <;> exact ⟨rfl, rfl⟩

def overrideSlot : Slot → Option Slot
  | .absent => none
  | t => some t

theorem fresh_dx (c : Config) (d : Dims) :
    (overrideSlot (real c d).dx).isSome =
      (!c.vector && c.quantize && !(c.fp8 && c.override)) := by
  rcases c with ⟨a, b, v, q, f, o, t⟩
  cases a <;> cases b <;> cases v <;> cases q <;> cases f <;> cases o <;> cases t <;> rfl

theorem delivered (c : Config) (d : Dims) (incoming : Slot) :
    TEFuser.dx incoming (overrideSlot (real c d).dx) =
      (overrideSlot (fake c d).dx).getD incoming := by
  rw [TEFuser.dx_correct, metadata]

def expected (k : Extra) (train fused : Bool) (x dy : Info) : List (Option Info) :=
  match k with
  | .ConstantScale => [some x.fresh, some dy.fresh]
  | .Dropout =>
    if train then
      [some x.fresh, some dy.fresh,
       some (if fused then ⟨.packed, .u8, x.device, .fresh⟩ else x.fresh)]
    else [some x, some dy, none]

theorem eager_correct {T : Type} {p : Ops T} {view : T → Info} (h : Contracts p view)
    (k : Extra) (train fused : Bool) (x dy : T) :
    run p view x x dy (eager k train fused) = expected k train fused (view x) (view dy) := by
  rw [compose h]
  cases k <;> cases train <;> cases fused <;> rfl

#print axioms metadata
#print axioms layout
#print axioms fresh_dx
#print axioms delivered
#print axioms eager_correct
end BiasMeta
