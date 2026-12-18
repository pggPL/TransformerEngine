-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import OpsMeta
import Fuser
import ExtractedActivationsCorrectness

namespace ActivationMeta
open LinearMeta OpsMeta

theorem metadata (c : Config) (d : Dims) : real c d = fake c d := by rfl

def dtype : Activation → DType
  | .fp32 => .fp32
  | .fp16 => .fp16
  | .bf16 => .bf16

def width (k : Nat) : Op → Nat
  | .GELU | .QGELU | .ReLU | .SReLU | .SiLU => k
  | _ => k / 2

def interleave : Op → Bool
  | .SwiGLU | .ClampedSwiGLU | .SiTUGLU => true
  | _ => false

def allocation (c : Config) (d : Dims) (k : Nat) (q : Option Quantizer) : Slot :=
  let shape := d.s :: (d.mid ++ [k])
  let ty := dtype c.activation
  match q with
  | none => .plain (dense shape) ty d.device
  | some role =>
    let columns := if c.nonTN then [] else
      [Buffer.mk .transpose (dense (k :: d.s :: d.mid)) .u8 d.device]
    .quantized shape ty d.device .current role
      (⟨.data, dense shape, .u8, d.device⟩ :: columns ++
        [⟨.scale_inv, dense [1], .fp32, d.device⟩])

theorem output (c : Config) (d : Dims) :
    (fake c d).out = allocation c d (width d.k c.op)
      (if c.qout then some .output else none) := by
  rcases c with ⟨a, _, _, _, q, _, _, t, _, op⟩
  cases a <;> cases q <;> cases t <;> cases op <;> rfl

theorem gradient (c : Config) (d : Dims) :
    (fake c d).dx = (if c.grad then allocation c d d.k
      (if c.qdx && !(c.blocks && interleave c.op) then some .gradInput else none)
      else .absent) := by
  rcases c with ⟨a, _, g, _, _, q, _, t, b, op⟩
  cases a <;> cases g <;> first | rfl | cases q <;> first | rfl |
    cases t <;> cases b <;> first | rfl | cases op <;> rfl

def aliasesInput : Slot → Bool
  | .alias .inp => true
  | _ => false

theorem saved_alias (c : Config) (d : Dims) :
    aliasesInput (real c d).saved =
      (c.grad && !c.cache &&
        (decide (c.source = .native) ||
          (decide (c.source = .fp32) && decide (c.activation = .fp32)))) := by
  rcases c with ⟨a, s, g, q, _, _, _, _, _, _⟩
  cases a <;> cases s <;> cases g <;> cases q <;> rfl

def payload (c : Config) (r : Result) := if c.grad then [r.saved] else []

theorem saved_roundtrip (c : Config) (d : Dims) (before after : List (List Slot)) :
    let chunks := before ++ payload c (real c d) :: after
    TEFuser.unpack chunks.flatten (TEFuser.ranges 0 (chunks.map List.length)) =
      before ++ payload c (fake c d) :: after := by
  rw [metadata]
  apply TEFuser.payload_roundtrip

def gateWidth : Extra → Axis
  | .ScaledSwiGLU | .ScaledSiTUGLU | .ScaledClampedQGeGLU => .half
  | _ => .full

def extraWidth : Extra → Axis
  | .SiLUGate => .full
  | _ => .rows

def extraGrad (train : Bool) : Extra → Bool
  | .SiLUGate => true
  | _ => train

theorem eager_correct {T : Type} {p : Ops T} {view : T → Info} (h : Contracts p view)
    (k : Extra) (train : Bool) (x r dy : T) (device : Nat)
    (hx : view x = ⟨.full, .fp32, device, .input⟩)
    (hr : view r = ⟨extraWidth k, .fp32, device, .extra⟩)
    (hg : view dy = ⟨gateWidth k, .fp32, device, .incoming⟩) :
    run p view x r dy (eager k train) =
      [some (view dy).fresh, some (view x).fresh,
        if extraGrad train k then some (view r).fresh else none, some (view x), some (view r)] := by
  rw [compose h, hx, hr, hg]
  cases k <;> cases train <;> rfl

#print axioms metadata
#print axioms output
#print axioms gradient
#print axioms saved_alias
#print axioms saved_roundtrip
#print axioms eager_correct
end ActivationMeta

namespace ActivationBiasMeta
open LinearMeta

theorem metadata (c : Config) (d : Dims) : real c d = fake c d := by rfl

def dtype : Activation → DType
  | .fp32 => .fp32
  | .fp16 => .fp16
  | .bf16 => .bf16

theorem bias_layout (c : Config) (d : Dims) :
    (fake c d).db = .plain (dense [d.k]) (dtype c.activation) d.device := by
  rcases c with ⟨_, a, _, _, _, _⟩
  cases a <;> rfl

#print axioms bias_layout
#print axioms metadata
end ActivationBiasMeta
