-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparseBoundary
import SparseAdmission
import SparseCorrectness
import SparseConstruction

namespace Sparse.Boundary

private theorem prefix_shape (x y : List Nat) :
    (∃ n, 2 ≤ n ∧ x = [n] ∧ y = [n]) ↔
      x.length = 1 ∧ 2 ≤ x.prod ∧ y.length = 1 ∧ 2 ≤ y.prod ∧ x = y := by
  constructor
  · rintro ⟨n,h,rfl,rfl⟩
    simp [h]
  · rintro ⟨h,n,_,_,rfl⟩
    match x with
    | [] => contradiction
    | a :: [] => exact ⟨a, by simpa using n, rfl, rfl⟩
    | a :: b :: xs => simp at h

theorem metadata (c : Context) (x : Tensor) (bf fp : List Tensor) :
    ¬ rejects c x bf fp ↔ Valid c x bf fp := by
  simp only [rejects, Valid, prefix_shape, not_or, not_exists, not_and, ne_eq]
  grind

theorem compression (c : Context) (kv score ape : Tensor) (r : Nat) (o : Bool) :
    ¬ compress c kv score ape r o ↔ Compressor c kv score ape r o := by
  cases o <;> simp [compress, Compressor, not_or, metadata] <;> grind

theorem selection (c : Context) (q key w : Tensor) (r k seq cap : Nat) :
    ¬ select c q key w r k seq cap ↔ Indexer c q key w r k seq cap := by
  simp [select, Indexer, not_or, metadata]
  grind

theorem attention (c : Context) (q kv block sink : Tensor) (indices : Option Tensor)
    (r window : Nat) (bound : Option Int) :
    ¬ attend c q kv block sink indices r window bound ↔
      Attention c q kv block sink indices r window bound := by
  cases indices <;> cases bound <;>
    simp [attend, Attention, not_or, metadata] <;> grind

open Sparse.Admission

structure Hardware where
  cuda : Bool
  major : Nat
  minor : Nat
  dtype : DType
  device : Nat

def Supported (h : Hardware) : Prop :=
  h.cuda ∧ h.major = 10 ∧ (h.minor = 0 ∨ h.minor = 3 ∨ h.minor = 7) ∧ h.dtype = .bf16

def prepared (h : Hardware) (b : Nat) : Context :=
  let seq := Tensor.mk [b+1] .i32 h.device true
  ⟨h.cuda,h.major,h.minor,seq,seq⟩

def activation (h : Hardware) (shape : List Nat) : Tensor := ⟨shape,h.dtype,h.device,true⟩

inductive Guard where
  | comp (width r : Nat) (overlap : Bool)
  | index (k r seq cap : Nat)
  | attention (window r : Nat) (k bound : Option Nat)

structure Audit where
  width : Nat
  checks : List Guard

def audit : Ops Audit where
  project _ x := x
  split x _ _ := x
  norm _ x := x
  view x shape := {x with width := (shape.getLast?.getD 0).toNat}
  transpose := id
  stop := id
  float := id
  param _ := ⟨0,[]⟩
  uniform _ _ := ⟨0,[]⟩
  packed x _ := x
  zeroTail x _ _ := x
  compress x _ _ _ _ r o _ := ⟨0, x.checks ++ [.comp x.width r o]⟩
  rope _ _ _ := ⟨0,[]⟩
  neg := id
  rotate x _ _ _ := x
  select _ key _ _ _ k r s cap _ := ⟨k, key.checks ++ [.index k r s cap]⟩
  attend _ _ key _ _ _ w r idx bound :=
    ⟨0, key.checks ++ (idx.map Audit.checks).getD [] ++ [.attention w r (idx.map Audit.width) bound]⟩
  grouped x _ := x

def program (c : Config) (l : Layout) (m : Mode) :=
  (pyAttention audit c l m ⟨0,[]⟩ ⟨0,[]⟩).1.checks

def calls (c : Config) (m : Mode) : List Guard :=
  let n := c.seq / c.ratio
  let k := min c.topK n
  if m = .hca then
    [.comp 512 c.ratio false, .attention c.window c.ratio none (some n)]
  else
    [.comp 1024 c.ratio true, .comp 256 c.ratio true,
     .index k c.ratio c.seq ((c.seq + c.ratio - 1) / c.ratio),
     .attention c.window c.ratio (some k) none]

theorem calls_exact (c : Config) (l : Layout) (m : Mode) : program c l m = calls c m := by
  cases l <;> cases m <;> rfl

def accepted (c : Config) (h : Hardware) (rows : Nat) : Guard → Prop
  | .comp width r o =>
    let x := activation h [c.tokens,width]
    ¬ compress (prepared h c.batch) x x ⟨[r,width],.fp32,h.device,true⟩ r o
  | .index k r s cap =>
    ¬ select (prepared h c.batch) (activation h [c.tokens,c.heads,128])
      (activation h [rows,128]) (activation h [c.tokens,c.heads]) r k s cap
  | .attention w r k bound =>
    let ids := k.map (fun size => Tensor.mk [c.tokens,size] .i32 h.device true)
    ¬ attend (prepared h c.batch) (activation h [c.tokens,64,512])
      (activation h [c.tokens,512]) (activation h [rows,512]) ⟨[64],.fp32,h.device,true⟩
      ids r w (bound.map Int.ofNat)

def plan (a : Request) : Config :=
  ⟨a.batch, if a.packed then a.tokens else a.batch * a.seq, a.seq,
   a.ratio, a.topK, a.indexHeads, a.window, a.qRank, a.groups, a.outRank⟩

def mode (a : Request) : Mode :=
  if a.kind == "compressed_sparse_attention" then (if a.context then .aux else .csa) else .hca

def layout (a : Request) : Layout :=
  if a.packed then .thd else if a.layout = "sbhd" then .sbhd else .bshd

def Python (a : Request) (h : Hardware) : Prop :=
  let rows := if a.packed then a.tokens / a.ratio else a.batch * (a.seq / a.ratio)
  PythonAccepts a ∧
  ∀ ask ∈ program (plan a) (layout a) (mode a), accepted (plan a) h rows ask

private theorem compression_check (c : Config) (h : Hardware) (rows w : Nat) (o : Bool)
    (even : w % 2 = 0) : accepted c h rows (.comp w c.ratio o) ↔
      Supported h ∧ 0 < c.batch ∧ 0 < c.ratio := by
  simp [accepted, compression, Compressor, Valid, activation, prepared, Supported,
    Tensor.last, even]
  grind

private theorem index_check (c : Config) (h : Hardware) (rows k s cap : Nat) :
    accepted c h rows (.index k c.ratio s cap) ↔
      Supported h ∧ 0 < c.batch ∧ 0 < c.ratio ∧ (c.heads = 32 ∨ c.heads = 64) ∧
      0 < k ∧ 0 < s ∧ 0 < cap := by
  simp [accepted, selection, Indexer, Valid, activation, prepared, Supported, Tensor.axis]
  grind

private theorem attention_check (c : Config) (h : Hardware) (rows : Nat)
    (k bound : Option Nat) :
    accepted c h rows (.attention c.window c.ratio k bound) ↔
      Supported h ∧ 0 < c.batch ∧ 0 < c.ratio ∧ 0 < c.window ∧
      (k = none → bound ≠ none) := by
  cases k <;> cases bound <;>
    simp [accepted, attention, Attention, Valid, activation, prepared, Supported, Tensor.axis,
      Tensor.rows, Tensor.last] <;> grind

private theorem plan_valid (a : Request) (h : Hardware) (rows : Nat) (v : ValidConfig a) :
    (∀ ask ∈ calls (plan a) (mode a), accepted (plan a) h rows ask) ↔
      Supported h ∧ 0 < a.batch := by
  have hr : 0 < a.ratio := by unfold ValidConfig Constructor at v; grind
  have hw : 0 < a.window := by unfold ValidConfig Constructor at v; grind
  have length : a.ratio ≤ a.seq := by unfold ValidConfig Packed at v; grind
  have full : 0 < a.seq / a.ratio := Nat.div_pos length hr
  have csa : a.csa → (a.indexHeads = 32 ∨ a.indexHeads = 64) ∧ 0 < a.topK := by
    unfold ValidConfig Constructor at v
    grind
  by_cases active : a.csa
  · obtain ⟨heads,k⟩ := csa active
    unfold Request.csa at active
    have positive : 0 < min a.topK (a.seq / a.ratio) := by omega
    cases ctx : a.context <;>
      simp [calls, mode, active, ctx, compression_check _ _ _ 1024 _ (by decide),
        compression_check _ _ _ 256 _ (by decide), index_check, attention_check] <;>
      simp only [plan, hr, hw, heads, Nat.lt_of_lt_of_le hr length] <;> grind
  · unfold Request.csa at active
    simp [calls, mode, active, compression_check _ _ _ 512 _ (by decide), attention_check]
    simp only [plan]
    grind

theorem public_iff (a : Request) (h : Hardware) :
    Python a h ↔ ValidConfig a ∧ Supported h ∧ 0 < a.batch := by
  unfold Python
  rw [← valid_iff_python, calls_exact]
  exact and_congr_right (fun v => plan_valid a h _ v)

#print axioms calls_exact
#print axioms public_iff

#print axioms metadata
#print axioms compression
#print axioms selection
#print axioms attention

theorem supported_short :
    Python witness ⟨true,10,0,.bf16,0⟩ ∧ ¬ EveryWindow witness [1,2] := by
  rw [public_iff]
  exact ⟨⟨(valid_iff_python _).mpr short_sequence.1, by simp [Supported], by decide⟩,
    short_sequence.2.2⟩

def Domain (a : Request) (h : Hardware) (lengths : List Nat) : Prop :=
  ValidConfig a ∧ Supported h ∧ Exact a lengths ∧ EveryWindow a lengths ∧
  (a.packed ∨ ∀ t ∈ lengths, t = a.seq) ∧ (a.ratio = 2 ∨ a.ratio = 4 ∨ a.ratio = 128)

def sample (aux : Bool) : Request :=
  {witness with
    kind := if aux then "compressed_sparse_attention" else "heavily_compressed_attention",
    layout := if aux then "thd" else "sbhd", context := aux, rank := if aux then 2 else 3,
    batch := 1, seq := 128, tokens := 128, ratio := if aux then 4 else 128,
    hasCu := aux, hasMax := aux, topK := 32}

theorem examples (aux : Bool) : Domain (sample aux) ⟨true,10,0,.bf16,0⟩ [128] := by
  cases aux <;> simp [Domain, sample, witness, ValidConfig, Constructor, Request.csa,
    Request.packed, Packed, Supported, Exact, EveryWindow]

#print axioms examples
#print axioms supported_short

end Sparse.Boundary

noncomputable section
namespace Sparse.Joint
open Sparse.Check Sparse.Admission Sparse.Boundary

def slice : Projection Expr := fun tag x offset width =>
  .op (.split offset width) (graph.project tag x) nilArg nilArg

theorem projection : ProjectionContract graph slice := by
  constructor <;> intros <;> rfl

def referenceRoots (c : Config) (l : Layout) (m : Mode) :=
  let (out,ctx) := Sparse.attention graph slice c l m Check.hidden cu
  out :: contextRoots ctx

theorem same_graph (c : Config) (l : Layout) (m : Mode) :
    attentionRoots c l m = referenceRoots c l m := by
  unfold attentionRoots referenceRoots
  rw [dsv4_correct projection]

def Realizes {n : Nat} (xs ys : List Expr) (p : Point n) (f : Child n)
    (real fake : Meta) : Prop :=
  xs.map (value p) = ys.map (value p) ∧
  xs.map (trace fake) = ys.map (trace real) ∧
  ∀ d g, HasDerivAt (objective p d g ys)
    (score d (xs.flatMap fun x => reverse f x (g x))) 0

theorem realizes {n : Nat} {xs ys : List Expr} {p : Point n} {f : Child n} {real fake : Meta}
    (same : xs = ys) (adj : Adjoint f) (compatible : Compatible real fake)
    (smooth : ∀ x ∈ ys, Smooth p f x) : Realizes xs ys p f real fake := by
  subst xs
  refine ⟨rfl, ?_, derivative adj ys smooth⟩
  exact List.map_congr_left fun x _ => Check.metadata compatible x

def OutputContract (a : Request) (h : Hardware) : Prop :=
  let c := plan a
  let l := layout a
  let m := mode a
  let rows := if l = .thd then c.tokens / c.ratio else c.batch * (c.seq / c.ratio)
  pyAttention (slots c h.device a.hidden (if m = .hca then 512 else 1024) 256)
    c l m (input c h.device a.hidden l) (prefixes c h.device) =
      (result c h.device a.hidden l, if m = .aux then some (context c h.device rows) else none)

theorem end_to_end {n : Nat} {p : Point n} {f : Child n} {real fake : Meta}
    (a : Request) (h : Hardware) (lengths : List Nat) (domain : Domain a h lengths)
    (custom : Bool) (initial : Option Nat)
    (adj : Adjoint f) (compatible : Compatible real fake)
    (smooth : ∀ x ∈ referenceRoots (plan a) (layout a) (mode a), Smooth p f x) :
    Python a h ∧
    Construction.pyPlan a custom initial = Construction.attention a custom initial ∧
    OutputContract a h ∧
    Realizes (attentionRoots (plan a) (layout a) (mode a))
      (referenceRoots (plan a) (layout a) (mode a)) p f real fake := by
  obtain ⟨v,target,hx,_⟩ := domain
  obtain ⟨batch,_,mem,_⟩ := hx
  refine ⟨(public_iff _ _).mpr ⟨v,target,?_⟩, Construction.geometry _ v.1 _ _,
    attention_slots _ _ _ _ _, realizes (same_graph _ _ _) adj compatible smooth⟩
  rw [batch]
  exact List.length_pos_of_mem mem

def compRef (c : Config) (packed weighted overlap : Bool) (width rows : Nat) :=
  let (out,opt) := Sparse.compression graph slice c packed weighted overlap width
    Check.hidden cu cc rows
  out :: opt.toList

def indexRef (c : Config) (packed ctx : Bool) (rows : Nat) :=
  let (ids,q,k,w) := Sparse.selection graph slice c packed Check.hidden residual cu cc rows
  ids :: (if ctx then [q,k,w] else [])

theorem same_compression (c : Config) (packed weighted overlap : Bool) (width rows : Nat) :
    compressorRoots c packed weighted overlap width rows =
      compRef c packed weighted overlap width rows := by
  unfold compressorRoots compRef
  rw [compressor_correct projection]

theorem same_indexer (c : Config) (packed ctx : Bool) (rows : Nat) :
    indexRoots c packed ctx rows = indexRef c packed ctx rows := by
  unfold indexRoots indexRef
  rw [indexer_correct projection]
  cases ctx <;> rfl

theorem compressor {n : Nat} {p : Point n} {f : Child n} {real fake : Meta}
    (c : Config) (h : Hardware) (rows inputSize dim : Nat) (packed weighted overlap : Bool)
    (ready : Supported h ∧ 0 < c.batch ∧ 0 < c.ratio ∧ (weighted → 0 < c.heads))
    (adj : Adjoint f) (compatible : Compatible real fake)
    (smooth : ∀ x ∈ compRef c packed weighted overlap (if overlap then dim + dim else dim) rows,
      Smooth p f x) :
    let width := (Construction.pyComp inputSize dim c.ratio
      (if weighted then c.heads else 0) overlap).projected
    let x := dense h.device (c.leading packed ++ [(inputSize : Int)])
    let b := prefixes c h.device
    accepted c h rows (.comp width c.ratio overlap) ∧
    pyCompression (slots c h.device inputSize width width) c packed weighted overlap width x b b rows =
      (dense h.device [rows,dim], if weighted then
        some (slab h.device (c.leading packed) [width,width,c.heads] 2) else none) ∧
    Realizes (compressorRoots c packed weighted overlap width rows)
      (compRef c packed weighted overlap width rows) p f real fake := by
  rw [Construction.compressor]
  dsimp only [Construction.compression]
  obtain ⟨hw, hb, hr, _⟩ := ready
  refine ⟨?_, ?_, realizes (same_compression _ _ _ _ _ _) adj compatible smooth⟩
  · cases overlap <;> simp [accepted, Boundary.compression, Compressor, Valid, activation, prepared,
      Tensor.last, hr] <;> unfold Supported at hw <;> grind
  · have eq := compressor_slots c h.device inputSize rows (if overlap then dim+dim else dim)
      packed weighted overlap
    have same : (if overlap then ((if overlap then dim+dim else dim : Nat) : Int) / 2
        else ((if overlap then dim+dim else dim : Nat) : Int)) = dim := by
      cases overlap <;> simp
      omega
    rw [eq, same]

theorem indexer {n : Nat} {p : Point n} {f : Child n} {real fake : Meta}
    (c : Config) (h : Hardware) (rows inputSize : Nat) (packed ctx : Bool)
    (ready : Supported h ∧ 0 < c.batch ∧ 0 < c.ratio ∧ c.ratio ≤ c.seq ∧
      (c.heads = 32 ∨ c.heads = 64) ∧ 0 < c.topK)
    (adj : Adjoint f) (compatible : Compatible real fake)
    (smooth : ∀ x ∈ indexRef c packed ctx rows, Smooth p f x) :
    let x := dense h.device (c.leading packed ++ [(inputSize : Int)])
    let r := dense h.device (c.leading packed ++ [(c.qRank : Int)])
    let b := prefixes c h.device
    Construction.pyIndex inputSize c.qRank 128 c.heads c.topK c.ratio =
      Construction.selection inputSize c.qRank 128 c.heads c.topK c.ratio ∧
    accepted c h rows (.comp 256 c.ratio true) ∧
    accepted c h rows (.index (min c.topK (c.seq / c.ratio)) c.ratio c.seq
      ((c.seq + c.ratio - 1) / c.ratio)) ∧
    pyIndex (slots c h.device inputSize 0 256) c packed ctx x r b b rows =
      (selected c h.device, if ctx then some (indexContext c h.device rows) else none) ∧
    Realizes (indexRoots c packed ctx rows) (indexRef c packed ctx rows) p f real fake := by
  obtain ⟨hw,hb,hr,hs,heads,k⟩ := ready
  refine ⟨Construction.indexer _ _ _ _ _ _, (compression_check _ _ _ _ _ (by decide)).mpr
    ⟨hw,hb,hr⟩, (index_check _ _ _ _ _ _).mpr ?_, index_slots _ _ _ _ _ _,
    realizes (same_indexer _ _ _ _) adj compatible smooth⟩
  have full : 0 < c.seq / c.ratio := Nat.div_pos hs hr
  exact ⟨hw,hb,hr,heads,by omega,by omega,Nat.div_pos (by omega) hr⟩

#print axioms compressor
#print axioms indexer
theorem consistent (n : Nat) (base : Dir n) (real : Meta) :
    ∃ (p : Point n) (f : Child n), p.base = base ∧ Adjoint f ∧ Compatible real real ∧
      ∀ x, Smooth p f x := by
  let p : Point n := ⟨fun _ => 0, base, fun _ => Prod.fst⟩
  let f : Child n := ⟨fun _ x _ _ => x, fun _ g _ => (g,0,0)⟩
  refine ⟨p, f, rfl, ?_, ?_, ?_⟩
  · intro k a b c x y z g
    cases k <;> simp [reference, f, dot]
  · constructor <;> intros <;> rfl
  · intro x
    induction x with
    | op k a b c i j l =>
      exact ⟨i,j,l,ContinuousLinearMap.fst ℝ (Vec n) (Vec n × Vec n),
        hasFDerivAt_fst, fun _ _ _ => rfl⟩
    | withData _ _ i _ => exact i
    | _ => trivial

#print axioms consistent
#print axioms projection
#print axioms same_graph
#print axioms realizes
#print axioms end_to_end

end Sparse.Joint
