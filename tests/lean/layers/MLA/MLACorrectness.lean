-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMLACorrectness
import Mathlib.Algebra.Group.Defs

namespace MLA
open LinearMeta

structure Direction (T : Type) where
  x : T
  gamma : T
  w : T

structure Differential (T : Type) where
  norm : Bool → T → T → T → T → T
  matmul : T → T → T → T → T
  rotate : T → T → T → T

variable {T R : Type} [AddMonoid R]

structure Adjoints (pair : T → T → R) (s : Model T) (j : Differential T)
    (fp8 centered : Bool) : Prop where
  norm : ∀ x g dx dg u, pair u (j.norm centered x g dx dg) =
    pair (s.normGrad centered u x (s.rmsInv x) g).1 dx +
    pair (s.normGrad centered u x (s.rmsInv x) g).2 dg
  matmul : ∀ v w dv dw u, pair u (j.matmul v w dv dw) =
    pair (s.dx fp8 u w) dv + pair (s.dw fp8 u v) dw
  rotate : ∀ u v c r, pair u (j.rotate v c r) = pair (s.pull u c r) v

def jvp (s : Model T) (j : Differential T) (a : Input T) (d : Direction T)
    (fp8 centered : Bool) : T :=
  let v := s.encode fp8 (s.norm centered a.x a.gamma)
  let dv := j.norm centered a.x a.gamma d.x d.gamma
  j.rotate (j.matmul v a.w dv d.w) a.cos a.sin

def pairing (pair : T → T → R) (d : Direction T) (result : Output T) (stored : T) : R :=
  pair result.dx d.x + pair result.dgamma d.gamma + pair (result.dw.getD stored) d.w

theorem backward_adjoint {o : Ops T} {s : Model T} {j : Differential T}
    {pair : T → T → R} {fp8 centered : Bool} (h : Contracts o s)
    (adj : Adjoints pair s j fp8 centered) (a : Input T) (d : Direction T)
    (fuse delay : Bool) (stored : T)
    (commit : (fuse || delay) = true →
      stored = s.dw fp8 (s.pull a.dq a.cos a.sin) (s.encode fp8 (s.norm centered a.x a.gamma))) :
    pairing pair d (extracted o a fp8 centered fuse delay) stored =
      pair a.dq (jvp s j a d fp8 centered) := by
  rw [projection_correct h]
  cases active : fuse || delay
  · simp [pairing, reference, jvp, active, adj.rotate, adj.matmul, adj.norm]
  · simp [pairing, reference, jvp, active, commit active, adj.rotate, adj.matmul, adj.norm]

theorem real_gradients (c : Profile) (device : Nat) :
    let m := real c device
    m.saved.length = 7 ∧
    m.dx = .plain (dense [64, if c.large then 3 else 1, 64]) .bf16 device ∧
    m.dgamma = .plain (dense [64]) .bf16 device ∧
    m.dw = if c.fuse || c.delay then .absent else .plain (dense [384, 64]) .bf16 device := by
  cases b : c.large <;> cases f : c.fuse <;> cases d : c.delay <;> simp [real, b, f, d]

theorem fake_matches_real (c : Profile) (device : Nat) (now : c.delay = false) :
    fake c device = real c device := by
  simp only [fake, real, now, Bool.false_eq_true, ite_false]

theorem delayed_unfused (c : Profile) (device : Nat)
    (later : c.delay = true) (ordinary : c.fuse = false) :
    (fake c device).dw ≠ (real c device).dw := by
  simp [fake, real, later, ordinary]

theorem fake_matches_iff (c : Profile) (device : Nat) :
    fake c device = real c device ↔ c.delay = false ∨ c.fuse = true := by
  constructor
  · intro h
    cases hd : c.delay
    · exact Or.inl rfl
    · right
      cases hf : c.fuse
      · exact False.elim (delayed_unfused c device hd hf (congrArg Meta.dw h))
      · rfl
  · rintro (now | fused)
    · exact fake_matches_real c device now
    · simp [fake, real, fused]

def queryLayout (batch device : Nat) : Slot :=
  let q := [64, batch, 3, 128]
  .quantized q .bf16 device .mxfp8 .output [
    ⟨.rowwise_data, dense q, .u8, device⟩,
    ⟨.rowwise_scale_inv, dense [64, batch, 3, 4], .u8, device⟩,
    ⟨.columnwise_data, dense q, .u8, device⟩,
    ⟨.columnwise_scale_inv, dense [2, batch, 3, 128], .u8, device⟩]

def savedLayout (batch device : Nat) (fp8 : Bool) : List Slot :=
  let tokens := 64 * batch
  let x := [tokens, 64]
  let w := [384, 64]
  let scales := (tokens + 127) / 128 * 4
  let v : Slot := if fp8 then .quantized x .bf16 device .mxfp8 .input [
    ⟨.columnwise_data, dense x, .u8, device⟩,
    ⟨.columnwise_scale_inv, dense [scales, 128], .u8, device⟩]
    else .plain (dense x) .bf16 device
  let param : Slot := if fp8 then .quantized w .bf16 device .mxfp8 .weight [
    ⟨.rowwise_data, dense w, .u8, device⟩,
    ⟨.rowwise_scale_inv, dense [384, 4], .u8, device⟩,
    ⟨.columnwise_data, dense w, .u8, device⟩,
    ⟨.columnwise_scale_inv, dense [12, 128], .u8, device⟩]
    else .plain (dense w) .bf16 device
  let pos := Slot.plain (dense [tokens, 32]) .bf16 device
  [.plain (dense x) .bf16 device, .plain (dense [tokens]) .fp32 device,
    .plain (dense [64]) .bf16 device, v, param, pos, pos]

theorem query_and_saves (c : Profile) (device : Nat) :
    let batch := if c.large then 3 else 1
    (real c device).query = queryLayout batch device ∧
    (real c device).saved = savedLayout batch device c.fp8 := by
  cases b : c.large <;> cases f : c.fp8 <;>
    simp only [real, b, f, Bool.false_eq_true, ite_false, ite_true] <;> exact ⟨rfl, rfl⟩

#print axioms backward_adjoint
#print axioms real_gradients
#print axioms query_and_saves
#print axioms fake_matches_real
#print axioms delayed_unfused
#print axioms fake_matches_iff
end MLA
