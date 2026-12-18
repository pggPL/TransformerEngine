-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace LayerMemory

structure Step where
  alloc : Nat
  temp : Nat
  free : Nat
  deriving Repr, DecidableEq

def peak (live : Nat) : List Step → Nat
  | [] => live
  | s :: xs => max (live + s.alloc + s.temp) (peak (live + s.alloc - s.free) xs)

def endLive (live : Nat) : List Step → Nat
  | [] => live
  | s :: xs => endLive (live + s.alloc - s.free) xs

def valid (live : Nat) : List Step → Prop
  | [] => True
  | s :: xs => s.free ≤ live + s.alloc ∧ valid (live + s.alloc - s.free) xs

theorem live_le_peak (live : Nat) (xs : List Step) : live ≤ peak live xs := by
  cases xs <;> simp [peak] <;> omega

theorem peak_append (live : Nat) (xs ys : List Step) :
    peak live (xs ++ ys) = max (peak live xs) (peak (endLive live xs) ys) := by
  induction xs generalizing live with
  | nil => simp [peak, endLive, Nat.max_eq_right (live_le_peak live ys)]
  | cons s xs ih => simp only [List.cons_append, peak, endLive, ih, Nat.max_assoc]

theorem endLive_append (live : Nat) (xs ys : List Step) :
    endLive live (xs ++ ys) = endLive (endLive live xs) ys := by
  induction xs generalizing live with
  | nil => rfl
  | cons s xs ih => exact ih _

theorem valid_append (live : Nat) (xs ys : List Step) :
    valid live (xs ++ ys) ↔ valid live xs ∧ valid (endLive live xs) ys := by
  induction xs generalizing live with
  | nil => simp [valid, endLive]
  | cons s xs ih => simp [valid, endLive, ih, and_assoc]

theorem training_peak (live incoming : Nat) (fwd bwd : List Step) :
    peak live (fwd ++ ⟨incoming, 0, 0⟩ :: bwd) =
      max (peak live fwd) (peak (endLive live fwd + incoming) bwd) := by
  rw [peak_append]
  simp [peak, Nat.max_eq_right (live_le_peak _ bwd)]

def covers : List Step → List Step → Prop
  | [], [] => True
  | b :: bs, a :: as =>
    a.alloc + a.temp ≤ b.alloc + b.temp ∧
    a.alloc + b.free ≤ b.alloc + a.free ∧ covers bs as
  | _, _ => False

theorem peak_bound {budget actual : List Step} {limit live : Nat}
    (h : covers budget actual) (start : live ≤ limit) :
    peak live actual ≤ peak limit budget ∧ endLive live actual ≤ endLive limit budget := by
  induction budget generalizing actual live limit with
  | nil => cases actual <;> simp_all [covers, peak, endLive]
  | cons b bs ih =>
    cases actual with
    | nil => exact False.elim h
    | cons a as =>
      obtain ⟨top, net, rest⟩ := h
      have step : live + a.alloc - a.free ≤ limit + b.alloc - b.free := by omega
      obtain ⟨p, e⟩ := ih rest step
      simp only [peak, endLive]
      omega

theorem training_peak_bound {fwd bwd f b : List Step} {limit grad live dy : Nat}
    (start : live ≤ limit) (incoming : dy ≤ grad) (hf : covers fwd f) (hb : covers bwd b) :
    peak live (f ++ ⟨dy, 0, 0⟩ :: b) ≤
      max (peak limit fwd) (peak (endLive limit fwd + grad) bwd) := by
  obtain ⟨p, e⟩ := peak_bound hf start
  have q := (peak_bound hb (Nat.add_le_add e incoming)).1
  rw [training_peak]
  omega

def storageBytes {I : Type} (size : I → Nat) (ids : List I) := (ids.map size).sum

private theorem sum_perm {xs ys : List Nat} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap => simp [Nat.add_left_comm]
  | trans _ _ left right => exact left.trans right

theorem storage_step {I : Type} (size : I → Nat) (old fresh scratch dead kept : List I)
    (unique : (old ++ fresh ++ scratch).Nodup) (split : (old ++ fresh).Perm (dead ++ kept)) :
    let live := storageBytes size old
    let xs : List Step := [⟨storageBytes size fresh, storageBytes size scratch, storageBytes size dead⟩]
    (dead ++ kept).Nodup ∧ valid live xs ∧ endLive live xs = storageBytes size kept ∧
      peak live xs = storageBytes size (old ++ fresh ++ scratch) := by
  have eq := sum_perm (split.map size)
  refine ⟨split.nodup (List.nodup_append.mp unique).1, ?_⟩
  simp at eq
  simp [valid, peak, endLive, storageBytes]
  omega

#print axioms peak_append
#print axioms endLive_append
#print axioms valid_append
#print axioms training_peak
#print axioms peak_bound
#print axioms training_peak_bound
#print axioms storage_step

end LayerMemory
