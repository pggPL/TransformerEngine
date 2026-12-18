-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import LayerMemory
import ExtractedPaddingMemory

open LayerMemory
namespace PaddingStorage

def rounded (a m : Nat) := (m + a - 1) / a * a

theorem row_bound (a : Nat) (ha : 0 < a) (groups : List Nat) :
    let rows := (groups.map (rounded a)).sum
    groups.sum ≤ rows ∧ rows ≤ groups.sum + groups.length * (a - 1) := by
  induction groups with
  | nil => simp
  | cons m ms ih =>
    have h := Nat.div_add_mod (m + a - 1) a
    have r := Nat.mod_lt (m + a - 1) ha
    rw [Nat.mul_comm] at h
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul, rounded] at *
    omega

structure Sizes where
  unrelated : Nat
  rowBytes : Nat
  padTmp : Nat
  trimTmp : Nat

def trace (s : Sizes) (pad active strided : Bool) (a : Nat) (groups : List Nat) :=
  let sizes := groups.map (if pad then padRows a else trimRows a)
  let x := groups.sum * s.rowBytes
  let y := sizes.sum * s.rowBytes
  (if pad then padTrace else trimTrace) x y s.padTmp s.trimTmp (groups == sizes) active strided

theorem memory (s : Sizes) (pad active strided : Bool) (a : Nat) (groups : List Nat) :
    let padded := groups.map (rounded a)
    let same := groups == padded
    let x := groups.sum * s.rowBytes
    let y := padded.sum * s.rowBytes
    let src := if pad then x else y
    let dst := if pad then y else x
    let start := s.unrelated + src
    let (f, b) := trace s pad active strided a groups
    let incoming := endLive start f + if active then dst else 0
    valid start f ∧ valid incoming b ∧
    peak start f = start + (if same then 0 else dst + if pad then s.padTmp else s.trimTmp) ∧
    endLive start f = start + (if same then 0 else dst) ∧
    peak incoming b = incoming + (if active && !same then
      src + (if strided then dst else 0) + (if pad then s.trimTmp else s.padTmp) else 0) ∧
    endLive incoming b = incoming + (if active && !same then src else 0) := by
  have hp : padRows = rounded := rfl
  have ht : trimRows = rounded := rfl
  cases pad <;> simp only [trace, hp, ht, Bool.false_eq_true, ↓reduceIte] <;>
    cases (groups == groups.map (rounded a)) <;> cases active <;> cases strided <;>
    simp [padTrace, trimTrace, valid, peak, endLive] <;> omega

#print axioms row_bound
#print axioms memory
end PaddingStorage
