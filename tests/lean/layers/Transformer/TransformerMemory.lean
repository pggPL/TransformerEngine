-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedTransformerMemory

namespace TransformerMemory
open LayerMemory

def pathBackward (x mask : Nat) (active : Bool) : List Step :=
  if active then [⟨x, 0, mask⟩, ⟨x, 0, x⟩] else []

theorem dropPath (x mask base : Nat) (enabled train : Bool) :
    let active := enabled && train
    let f := pyPath x mask enabled train
    let b := pathBackward x mask active
    let start := endLive base f + x
    valid base f ∧ peak base f = base + (if active then max (2 * mask) (mask + 2 * x) else 0) ∧
    endLive base f = base + (if active then mask + x else 0) ∧
    valid start b ∧ peak start b = start + (if active then x + (x - mask) else 0) ∧
    endLive start b = base + x + (if active then 2 * x else 0) := by
  cases enabled <;> cases train <;>
    simp [pyPath, pathBackward, valid, peak, endLive] <;> omega

structure Block where
  saved : Nat
  localOut : Nat
  returned : Nat
  grad : Nat
  edge : Nat
  fScratch : Nat
  bScratch : Nat

def Block.hold (a : Block) := a.saved + a.localOut + a.returned
def Block.writes (a : Block) := a.grad + a.edge
def Block.fwd (a : Block) : Step := ⟨a.hold, a.fScratch, 0⟩
def Block.bwd (a : Block) : Step := ⟨a.writes, a.bScratch, a.saved⟩

structure Shape where
  seq : Nat
  batch : Nat
  hidden : Nat
  dropTemp : Nat
  gradTemp : Nat

def Shape.x (s : Shape) := s.seq * s.batch * s.hidden * 4
def Shape.mask (s : Shape) := s.seq * 4
def Shape.dropout (s : Shape) := s.seq * s.batch * s.hidden

def merge (s : Shape) (parallel last path add : Bool) : Block :=
  let d := if path then s.mask else 0
  let extra := if path then (if add then s.x else 0) + max d (2 * s.x) else s.x
  { saved := s.dropout + d + if last then 0 else s.x
    localOut := 0
    returned := if last then s.x else 0
    grad := if add && !parallel then s.hidden * 4 else 0
    edge := s.x
    fScratch := extra + s.dropTemp
    bScratch := s.x + s.gradTemp }

structure Children where
  attention : Block
  cross : Block
  mlp : Block
  finish : Block

def resolve (s : Shape) (p : Children) (parallel : Bool) : List Op → List Block
  | [] => []
  | op :: rest =>
    let child := match op with
      | .attention => p.attention
      | .cross => p.cross
      | .mlp => p.mlp
      | .finish => p.finish
      | .merge path add => merge s parallel rest.isEmpty path add
    child :: resolve s p parallel rest

def plan (s : Shape) (p : Children) (dec final parallel path bias : Bool) :=
  resolve s p parallel (pyBlocks dec final parallel path bias)

def sum (f : Block → Nat) (xs : List Block) := (xs.map f).sum

@[simp] private theorem sum_cons (f : Block → Nat) (a : Block) (xs : List Block) :
    sum f (a :: xs) = f a + sum f xs := by simp [sum]

private theorem writes (xs : List Block) :
    sum Block.writes xs = sum Block.grad xs + sum Block.edge xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    simp only [sum_cons, Block.writes, ih]
    omega

def forward : List Block → List Step
  | [] => []
  | a :: xs => a.fwd :: forward xs

def backward : List Block → List Step
  | [] => []
  | a :: xs => backward xs ++ [a.bwd]

def fwdPeak : List Block → Nat
  | [] => 0
  | a :: xs => a.hold + max a.fScratch (fwdPeak xs)

def bwdPeak : List Block → Nat
  | [] => 0
  | a :: xs => a.saved + max (bwdPeak xs) (sum Block.writes xs + a.writes + a.bScratch)

theorem forward_exact (base : Nat) (xs : List Block) :
    valid base (forward xs) ∧
    endLive base (forward xs) = base + sum Block.saved xs + sum Block.returned xs +
      sum Block.localOut xs ∧
    peak base (forward xs) = base + fwdPeak xs := by
  induction xs generalizing base with
  | nil => simp [forward, valid, endLive, peak, sum, fwdPeak]
  | cons a xs ih =>
    obtain ⟨v, e, p⟩ := ih (base + a.hold)
    simp [forward, valid, endLive, peak, Block.fwd, v, e, p, fwdPeak]
    unfold Block.hold
    omega

theorem backward_exact (base : Nat) (xs : List Block) :
    let start := base + sum Block.saved xs
    valid start (backward xs) ∧
    endLive start (backward xs) = base + sum Block.grad xs + sum Block.edge xs ∧
    peak start (backward xs) = base + bwdPeak xs := by
  induction xs generalizing base with
  | nil => simp [backward, valid, endLive, peak, sum, bwdPeak]
  | cons a xs ih =>
    obtain ⟨v, e, p⟩ := ih (base + a.saved)
    have h : base + sum Block.saved (a :: xs) = base + a.saved + sum Block.saved xs := by
      simp [Nat.add_assoc]
    simp only [backward, h, valid_append, endLive_append, peak_append, v, e, p]
    simp [valid, endLive, peak, bwdPeak, writes, Block.bwd, Block.writes]
    omega

#print axioms dropPath
#print axioms forward_exact
#print axioms backward_exact

def architecture (dec final parallel path bias : Bool) : List Op :=
  if parallel then
    if dec || final then [] else [.attention, .mlp, .merge path true]
  else
    [.attention, .merge path bias] ++
    (if dec then [.cross, .merge false bias] else []) ++
    [.mlp, .merge path bias] ++ (if final then [.finish] else [])

theorem order (dec final parallel path bias : Bool) :
    pyBlocks dec final parallel path bias = architecture dec final parallel path bias := by
  cases dec <;> cases final <;> cases parallel <;> cases path <;> cases bias <;> rfl

def high : List Block → Nat
  | [] => 0
  | a :: xs => max a.bScratch (high xs)

def cap (xs : List Block) :=
  sum Block.saved xs + sum Block.writes xs + high xs

private theorem capped (xs : List Block) : bwdPeak xs ≤ cap xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons a xs ih =>
    simp only [bwdPeak, cap, sum_cons, high] at *
    omega

private theorem perm_sum {xs ys : List Block} (h : xs.Perm ys) (f : Block → Nat) :
    sum f xs = sum f ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [sum_cons, ih]
  | swap => simp [Nat.add_left_comm]
  | trans _ _ left right => exact left.trans right

private theorem perm_high {xs ys : List Block} (h : xs.Perm ys) : high xs = high ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [high, ih]
  | swap => simp only [high]; omega
  | trans _ _ left right => exact left.trans right

private theorem end_le (live : Nat) (xs : List Step) : endLive live xs ≤ peak live xs := by
  induction xs generalizing live with
  | nil => exact Nat.le_refl _
  | cons s xs ih => exact Nat.le_trans (ih _) (Nat.le_max_right _ _)

def release (xs : List Step) (amount : Nat) := xs ++ [⟨0, 0, amount⟩]

private theorem cleanup (base : Nat) (xs : List Step) (n keep : Nat)
    (v : valid base xs) (e : endLive base xs = keep + n) :
    valid base (release xs n) ∧ endLive base (release xs n) = keep ∧
    peak base (release xs n) = peak base xs := by
  have bound := end_le base xs
  simp [release, valid_append, endLive_append, peak_append, v, e, valid, endLive, peak]
  omega

theorem transformer (s : Shape) (p : Children) (dec final parallel path bias : Bool)
    (base : Nat) (ys : List Block)
    (h : ys.Perm (plan s p dec final parallel path bias)) :
    let xs := resolve s p parallel (architecture dec final parallel path bias)
    let f := release (forward (plan s p dec final parallel path bias)) (sum Block.localOut xs)
    let start := endLive base f + s.x
    let b := release (backward ys) (sum Block.edge xs)
    let permanent := base + sum Block.returned xs + s.x
    valid base f ∧ peak base f = base + fwdPeak xs ∧
    start = permanent + sum Block.saved xs ∧
    valid start b ∧ endLive start b = permanent + sum Block.grad xs ∧
    peak start b = permanent + bwdPeak ys ∧ peak start b ≤ permanent + cap xs := by
  simp only [plan, order] at h ⊢
  let xs := resolve s p parallel (architecture dec final parallel path bias)
  let permanent := base + sum Block.returned xs + s.x
  obtain ⟨vf, ef, pf⟩ := forward_exact base xs
  obtain ⟨vf', ef', pf'⟩ := cleanup _ _ _ _ vf ef
  have start : endLive base (release (forward xs) (sum Block.localOut xs)) + s.x =
      permanent + sum Block.saved ys := by
    rw [ef', perm_sum h]
    change base + sum Block.saved xs + sum Block.returned xs + s.x =
      base + sum Block.returned xs + s.x + sum Block.saved xs
    omega
  obtain ⟨vb, eb, pb⟩ := backward_exact permanent ys
  obtain ⟨vb', eb', pb'⟩ := cleanup _ _ _ _ vb eb
  rw [perm_sum h Block.edge] at vb' eb' pb'
  rw [perm_sum h Block.grad] at eb'
  have bound := capped ys
  rw [cap, perm_sum h, perm_sum h, perm_high h] at bound
  rw [start]
  refine ⟨vf', pf'.trans pf, congrArg (permanent + ·) (perm_sum h _), vb', eb',
    pb'.trans pb, ?_⟩
  rw [pb'.trans pb]
  exact Nat.add_le_add_left bound _

#print axioms order
#print axioms transformer

def mergeTrace (s : Shape) (path add : Bool) : List Step :=
  let bias := if add then s.x else 0
  let before := [⟨bias, 0, 0⟩, ⟨s.x + s.dropout, s.dropTemp, if path then 0 else bias⟩]
  if path then
    before ++ pyPath s.x s.mask true true ++
      [⟨0, 0, s.x⟩, ⟨s.x, 0, s.x + bias⟩]
  else before ++ [⟨s.x, 0, s.x⟩]

theorem merge_bound (s : Shape) (base : Nat) (parallel last path add : Bool) :
    let a := merge s parallel last path add
    let xs := mergeTrace s path add
    valid base xs ∧ endLive base xs = base + a.hold ∧
      peak base xs ≤ base + a.hold + a.fScratch := by
  cases path <;> cases last <;> cases add <;>
    simp [mergeTrace, pyPath, merge, valid, peak, endLive, Block.hold] <;> omega

#print axioms merge_bound

theorem training_bound (s : Shape) (p : Children) (dec final parallel path bias : Bool)
    (base : Nat) (ys : List Block) (f b : List Step)
    (h : ys.Perm (plan s p dec final parallel path bias))
    (hf : covers (release (forward (plan s p dec final parallel path bias))
      (sum Block.localOut (plan s p dec final parallel path bias))) f)
    (hb : covers (release (backward ys) (sum Block.edge (plan s p dec final parallel path bias))) b) :
    let xs := plan s p dec final parallel path bias
    peak base (f ++ ⟨s.x, 0, 0⟩ :: b) ≤
      max (base + fwdPeak xs) (base + sum Block.returned xs + s.x + cap xs) := by
  have bound := training_peak_bound (Nat.le_refl base) (Nat.le_refl s.x) hf hb
  obtain ⟨_, pf, _, _, _, _, pb⟩ := transformer s p dec final parallel path bias base ys h
  simp only [plan, order] at bound pf pb ⊢
  rw [pf] at bound
  omega

#print axioms training_bound

end TransformerMemory
