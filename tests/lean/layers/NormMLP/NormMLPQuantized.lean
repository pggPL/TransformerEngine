-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormMLPQuantized

namespace NormMLP.Quantized
open Joint TELinear NormMeta

variable {m k n h : ℕ}

def reference (p : Layers m k n h) (q : Quantizers m k n h)
    (c : Profile) (a : Inputs m k n h) : Values m k n h :=
  let s := p.norm c.rms false a.eps a.x a.gamma (if c.rms then none else some a.beta)
  let x := q.x1 s.y
  let z := forward x (q.w1 a.w₁) (if c.bias then a.b₁ else 0)
  let u := q.x2 (p.act c.act z)
  let g := q.g2 a.g
  let dz := p.actBack c.act (dX g (q.w2 a.w₂)) z
  let dn := dX (q.g1 dz) (q.w1 a.w₁) + if c.aux then a.residual else 0
  let back := p.normBack c.rms false dn a.x (if c.rms then none else some s.mean) s.inv a.gamma
  { y := forward u (q.w2 a.w₂) (if c.bias then a.b₂ else 0)
    norm := if c.aux then some s.y else none
    dx := some back.dx
    gamma := some back.dgamma
    beta := if c.rms then none else some back.dbeta
    w1 := if c.dw1 then some (dW (q.g1 dz) x) else none
    b1 := if c.bias then some (db dz) else none
    w2 := if c.dw2 then some (dW g u) else none
    b2 := if c.bias then some (db a.g) else none }

set_option maxHeartbeats 1500000 in
theorem products {t₁ : Tex n k} {t₂ : Tex k h} (h₁ : TexContracts t₁) (h₂ : TexContracts t₂)
    (p : Layers m k n h) (q : Quantizers m k n h) (c : Profile) (a : Inputs m k n h) :
    executed p t₁ t₂ q c a = reference p q c a := by
  cases r : c.rms <;> cases b : c.bias <;> cases u : c.aux <;>
    simp [executed, reference, r, b, u, h₁.tn, h₁.nn, h₁.nt, h₂.tn, h₂.nn, h₂.nt]

theorem metadata (r : Recipe) (train : Bool) (c : Profile) :
    agree (real r train c) (fake r train c) := by
  cases r <;> rfl

variable {A B : Type}

def pick (c : Cache) (present : Bool) (fresh old : A) :=
  if c.known && !c.sharded && !c.first && present then old else fresh

def nextCache (c : Cache) (present : Bool) (fresh old : A) : Option A :=
  if c.known && !c.sharded then some (pick c present fresh old)
  else if present then some old else none

def expected (c : Cache) (a u : A) (b v : B) : Operands A B :=
  let x := pick c c.present1 a u
  let y := pick c c.present2 b v
  ⟨x, y, if c.train then some x else none, if c.train then some y else none,
   nextCache c c.present1 a u, nextCache c c.present2 b v⟩

theorem operands (c : Cache) (a u : A) (b v : B) :
    used c a u b v = expected c a u b v := by
  simp [used, expected, nextCache, pick]
  grind

theorem refresh_reuse (c : Cache) (a u : A) (b v : B) (h : c.sharded = false) :
    let first := used { c with known := true, first := true } a u b v
    let later := { c with known := true, first := false, present1 := true, present2 := true }
    used later a (first.cache1.getD u) b (first.cache2.getD v) = expected later a a b b := by
  simp [operands, expected, nextCache, pick, h]

def mismatch (c : Cache) : Bool :=
  c.w32 && !c.sharded &&
    (if c.known then c.first || !c.present1 || !c.present2 else c.train)

set_option maxHeartbeats 1500000 in
theorem cache_iff (c : Cache) :
    agree (realCache c) (fakeCache c) ↔ mismatch c = false := by
  simp [agree, realCache, fakeCache, mismatch]
  split_ifs <;> simp_all <;> decide

def physical : Slot → Slot
  | some (.tensor l _ d (some r) parts) => some (.tensor l "" d (some r) parts)
  | other => other

set_option maxHeartbeats 1500000 in
theorem physical_layout (c : Cache) :
    (realCache c).map physical = (fakeCache c).map physical := by
  simp [realCache, fakeCache]
  split_ifs <;> simp_all <;> decide

#print axioms physical_layout
#print axioms cache_iff
#print axioms products
#print axioms metadata
#print axioms operands
#print axioms refresh_reuse

end NormMLP.Quantized
