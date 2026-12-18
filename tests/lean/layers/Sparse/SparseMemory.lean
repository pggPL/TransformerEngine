-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparseMemory

namespace SparseMemory
open LayerMemory

structure Phase where
  kept : Nat
  saved : Nat
  transient : Nat
  grad : Nat

structure Work where
  fwd : Nat
  bwd : Nat

structure Profile where
  entry : Nat
  incoming : Nat
  a : Phase
  b : Phase
  c : Phase
  ab : Nat
  cb : Nat
  ba : Nat
  wa : Work
  wb : Work
  wc : Work

def Phase.live (s : Phase) := s.kept + s.saved + s.transient

namespace Profile

variable (p : Profile)

def output := p.a.kept + p.b.kept + p.c.kept
def tape := p.a.saved + p.b.saved + p.c.saved
def grads := p.a.grad + p.b.grad + p.c.grad

def forwardExtra :=
  let a := Phase.live p.a
  let ab := a + Phase.live p.b
  max (a + p.ab + p.wa.fwd)
    (max (ab + p.ab + p.wb.fwd) (ab + Phase.live p.c + p.wc.fwd))

def backwardExtra :=
  let cb := p.c.grad + p.b.grad
  max (p.tape + p.c.grad + p.cb + p.wc.bwd)
    (max (p.a.saved + p.b.saved + cb + p.cb + p.ba + p.wb.bwd)
      (p.a.saved + p.grads + p.ba + p.wa.bwd))

abbrev Order := Step → Step → Step → List Step

def forward (order : Order) :=
  order ⟨Phase.live p.a + p.ab, p.wa.fwd, 0⟩
        ⟨Phase.live p.b, p.wb.fwd, p.ab⟩
        ⟨Phase.live p.c, p.wc.fwd, p.a.transient + p.b.transient + p.c.transient⟩

def backward (order : Order) :=
  (order ⟨p.a.grad, p.wa.bwd, p.a.saved + p.ba⟩
         ⟨p.b.grad + p.ba, p.wb.bwd, p.b.saved + p.cb⟩
         ⟨p.c.grad + p.cb, p.wc.bwd, p.c.saved⟩).reverse

def checked (actual : Profile) (order : Order) : Prop :=
  let f := actual.forward order
  let b := actual.backward order
  let after := endLive p.entry f
  let start := after + p.incoming
  let base := p.entry + p.output + p.incoming
  valid p.entry f ∧ after = p.entry + p.output + p.tape ∧
  peak p.entry f = p.entry + p.forwardExtra ∧
  valid start b ∧ endLive start b = base + p.grads ∧ peak start b = base + p.backwardExtra

private theorem peak3 (live : Nat) (a b c : Step) :
    peak live [a,b,c] =
      let x := live + a.alloc - a.free
      let y := x + b.alloc - b.free
      max (live + a.alloc + a.temp) (max (x + b.alloc + b.temp) (y + c.alloc + c.temp)) := by
  simp [peak]
  omega

private theorem matchPeak {a b c x y z : Nat} (ha : a = x) (hb : b = y) (hc : c = z) :
    max a (max b c) = max x (max y z) := by rw [ha, hb, hc]

theorem schedule : p.checked p (fun a b c => [a,b,c]) := by
  simp [checked, forward, backward, endLive, peak3, valid, output, tape, grads,
    forwardExtra, backwardExtra, Phase.live, ← Nat.add_max_add_left]
  repeat' first | apply And.intro | apply matchPeak | omega

theorem backward_increment {actual : Profile} {order : Order}
    (h : p.checked actual order) :
    let start := endLive p.entry (actual.forward order) + p.incoming
    peak start (actual.backward order) = start + (p.backwardExtra - p.tape) := by
  obtain ⟨_, after, _, _, _, top⟩ := h
  have := live_le_peak (endLive p.entry (actual.forward order) + p.incoming)
    (actual.backward order)
  omega

end Profile

structure Saves where
  comp : Nat → Nat
  attn : Nat → Nat → Nat → Nat → Nat
  rope : Nat → Nat

def actual : Saves := ⟨compSaved, attnSaved, ropeSaved⟩
def expected : Saves :=
  ⟨fun part => part + part, fun kv out lse ids => kv + out + lse + ids,
   fun table => table + table⟩

structure Shape where
  batch : Nat
  tokens : Nat
  seq : Nat
  ratio : Nat
  packed : Bool
  hidden : Nat
  rank : Nat
  heads : Nat
  topK : Nat
  rotary : Nat
  window : Nat
  groups : Nat
  outRank : Nat

def Shape.blocks (s : Shape) := s.seq / s.ratio
def Shape.rows (s : Shape) :=
  if s.packed then s.tokens / s.ratio else s.batch * s.blocks

def Shape.x (s : Shape) := 2 * s.tokens * s.hidden
def Shape.residual (s : Shape) := 2 * s.tokens * s.rank
def Shape.prefixes (s : Shape) := 4 * (s.batch + 1)
def Shape.indexK (s : Shape) := min s.topK s.blocks
def Shape.indices (s : Shape) := 4 * s.tokens * s.indexK
def Shape.context (s : Shape) :=
  2 * (s.tokens * s.heads * 128 + s.rows * 128 + s.tokens * s.heads)

structure Budget where
  baseline : Nat
  a : Work
  b : Work
  c : Work
  paramsA : Nat
  paramsB : Nat
  paramsC : Nat

def mask (s : Shape) := if s.packed then s.rows else 0

def compressedTape (t : Saves) (s : Shape) (width projected : Nat) :=
  t.comp (2 * s.tokens * projected) + mask s + 2 * s.rows * width + 4 * s.rows

def compressor (s : Shape) (w : Budget) (width : Nat) (overlap weighted : Bool)
    (t : Saves) : Profile :=
  let projected := if overlap then 2 * width else width
  let weights := if weighted then 2 * s.tokens * s.heads else 0
  let slab := 4 * s.tokens * projected + weights
  let raw := 2 * s.rows * width
  let a := Phase.mk (if weighted then slab else 0) 0 (if weighted then 0 else slab)
    (s.x + w.paramsA)
  let b := Phase.mk 0 (t.comp (2 * s.tokens * projected) + mask s + raw) (mask s)
    w.paramsB
  let c := Phase.mk raw (4 * s.rows) 0 w.paramsC
  ⟨w.baseline + s.x + 2 * s.prefixes, raw + weights, a, b, c,
   0, raw, 4 * s.tokens * projected, w.a, w.b, w.c⟩

def indexTables (s : Shape) (t : Saves) :=
  t.rope (4 * s.seq * s.rotary) + t.rope (4 * s.blocks * s.rotary)

def indexer (s : Shape) (w : Budget) (ctx : Bool) (t : Saves) : Profile :=
  let slab := 2 * s.tokens * (512 + s.heads)
  let key := 2 * s.rows * 128
  let compressed := compressedTape t s 128 256
  let tables := indexTables s t
  let a := if ctx then Phase.mk 0 compressed key (s.x + w.paramsA)
           else Phase.mk 0 0 (compressed + key) 0
  let b := if ctx then Phase.mk s.context tables 0 (s.residual + w.paramsB)
           else Phase.mk 0 0 (tables + s.context) 0
  let c := Phase.mk s.indices 0 0 0
  let train := fun work : Work => if ctx then work else {work with bwd := 0}
  ⟨w.baseline + s.x + s.residual + 2 * s.prefixes, if ctx then s.context else 0,
   a, b, c, slab, 0, if ctx then key else 0, train w.a, train w.b, ⟨w.c.fwd, 0⟩⟩

inductive Mode where
  | hca | csa | aux
  deriving DecidableEq

def dsv4 (s : Shape) (w : Budget) (mode : Mode) (repack : Bool) (normTape : Nat)
    (t : Saves) : Profile :=
  let aux := decide (mode = .aux)
  let csa := decide (mode ≠ .hca)
  let copy := if repack then s.x else 0
  let q := 2 * s.tokens * 64 * 512
  let kv := 2 * (s.tokens + s.rows) * 512
  let ids := if csa then s.indices else 0
  let prefixBytes := if s.packed then s.prefixes else 2 * s.prefixes
  let tokens := t.rope (4 * s.seq * s.rotary)
  let tables := tokens + indexTables s t
  let main := compressedTape t s 512 (if csa then 1024 else 512)
  let index := if aux then compressedTape t s 128 256 + indexTables s t else 0
  let slab := 2 * s.tokens * (s.rank + 512)
  let teacher := q + kv + ids
  let kept := if aux then teacher + s.context else 0
  let saves := copy + prefixBytes + s.residual + normTape + tables + main + index
  let a := Phase.mk kept (saves + if aux then 0 else q)
    (slab + if aux then 0 else kv + ids) (s.x + w.paramsA)
  let slots := s.window + if csa then s.indexK else s.blocks
  let attn := t.attn kv q (4 * s.tokens * 64) (4 * s.tokens * slots)
  let b := Phase.mk 0 attn 0 w.paramsB
  let grouped := 2 * s.tokens * s.groups * s.outRank
  let c := Phase.mk s.x (tokens + q + grouped) 0 w.paramsC
  let entry := w.baseline + s.x + if s.packed then s.prefixes else 0
  let incoming := s.x + if aux then s.context else 0
  ⟨entry, incoming, a, b, c, 0, q, q + kv, w.a, w.b,
    ⟨max copy w.c.fwd, w.c.bwd⟩⟩

theorem compressor_memory (s : Shape) (w : Budget) (width : Nat) (overlap weighted : Bool) :
    let profile := compressor s w width overlap weighted
    (profile expected).checked (profile actual) compOrder :=
  Profile.schedule _

theorem indexer_memory (s : Shape) (w : Budget) (ctx : Bool) :
    let profile := indexer s w ctx
    (profile expected).checked (profile actual) indexOrder :=
  Profile.schedule _

theorem dsv4_memory (s : Shape) (w : Budget) (mode : Mode) (repack : Bool) (normTape : Nat) :
    let profile := dsv4 s w mode repack normTape
    (profile expected).checked (profile actual) dsOrder :=
  Profile.schedule _

#print axioms Profile.schedule
#print axioms Profile.backward_increment
#print axioms compressor_memory
#print axioms indexer_memory
#print axioms dsv4_memory

end SparseMemory
