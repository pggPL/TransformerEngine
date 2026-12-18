-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedPaddingAdmission
import PaddingCorrectness

namespace RowLayout

def alignment (custom : Nat) : Recipe → Nat
  | .ordinary => 16
  | .mx => 32
  | .nv => 128
  | .custom => custom

theorem cached (a b given : Nat) (s : Bool) (x y : Recipe) :
    let first := if s then given else alignment a x
    padAlign a b given s x y = (first, first) ∧ trimAlign a b given s x y = (first, first) := by
  cases s <;> cases x <;> cases y <;> exact ⟨rfl, rfl⟩

def ValidConfig (count : Nat) (xs : List Nat) (a given : Nat) (s : Bool) (r : Recipe) :=
  xs.length = count ∧ (if s then 0 < given else 0 < alignment a r)

theorem valid_iff_python (count : Nat) (xs : List Nat) (a b given : Nat) (s : Bool)
    (r next : Recipe) :
    ValidConfig count xs a given s r ↔
      padAccepts count xs ∧ trimAccepts count xs ∧
      0 < (padAlign a b given s r next).2 ∧ 0 < (trimAlign a b given s r next).2 := by
  rw [(cached a b given s r next).1, (cached a b given s r next).2]
  cases s <;> simp [ValidConfig, padAccepts, trimAccepts]

theorem same_iff (xs : List Nat) (a : Nat) (ha : 0 < a) :
    xs = xs.map (padSize a) ↔ ∀ m ∈ xs, a ∣ m := by
  have one (m : Nat) : m = padSize a m ↔ a ∣ m := by
    refine ⟨fun h => h.symm ▸ (aligned a m ha).2.2, ?_⟩
    rintro ⟨k, rfl⟩
    obtain ⟨lower, upper, j, hj⟩ := aligned a (a*k) ha
    rw [hj] at lower upper ⊢
    rw [← Nat.mul_succ] at upper
    have := Nat.le_of_mul_le_mul_left lower ha
    have := Nat.lt_of_mul_lt_mul_left upper
    congr 1
    omega
  induction xs with
  | nil => simp
  | cons m xs ih => simp only [List.map_cons, List.cons.injEq, one, ih, List.forall_mem_cons]

theorem grouped_alignment (a required : Nat) (ha : 0 < a) :
    (∀ m, required ∣ padSize a m) ↔ required ∣ a := by
  constructor
  · intro h
    have h1 : padSize a 1 = a := by
      unfold padSize
      rw [show 1 + a - 1 = a by omega, Nat.div_self ha, Nat.one_mul]
    simpa [h1] using h 1
  · exact fun h m => Nat.dvd_trans h (aligned a m ha).2.2

theorem mx_one_row :
    padSize (alignment 0 .mx) 1 = 32 ∧ ¬128 ∣ padSize (alignment 0 .mx) 1 := by decide

open LinearMeta Derivative

def layout (groups : List Nat) (w d : Nat) (t : DType) :=
  Slot.plain (dense [groups.sum, w]) t d

def both (k : RowMetadata.Children) (sizes pads : List Nat) (w d : Nat) (t : DType) :=
  let src := layout sizes w d t
  let dst := layout pads w d t
  let same := sizes == pads
  (RowMetadata.pad k sizes pads w d t src dst same true true,
   RowMetadata.trim k sizes pads w d t dst src same true true)

private theorem descriptors {k : RowMetadata.Children} (hk : RowMetadata.Contract k)
    (sizes pads : List Nat) (w d : Nat) (t : DType) :
    let src := layout sizes w d t
    let dst := layout pads w d t
    let saved := if sizes == pads then none else some (sizes, pads, true)
    both k sizes pads w d t =
      (⟨dst, saved, src⟩, ⟨src, saved, dst⟩) := by
  let src := layout sizes w d t
  let dst := layout pads w d t
  have p := RowMetadata.metadata hk true (sizes == pads) true true sizes pads w d t src dst
  have r := RowMetadata.metadata hk false (sizes == pads) true true sizes pads w d t dst src
  cases hs : sizes == pads
  · simp [hs, RowMetadata.expected] at p r
    simp [both, hs]
    exact ⟨p, r⟩
  · have eq := beq_iff_eq.mp hs
    subst pads
    simp [RowMetadata.expected, src, dst] at p r
    simp [both, p, r]

theorem public_pair {V : Type} [Zero V] [Add V] [SMul ℝ V]
    (prod : V → V → ℝ) (zero : ∀ y, prod 0 y = 0)
    (linear : ∀ x u y t, prod (x + t • u) y = prod x y + t * prod u y)
    (symm : ∀ x y, prod x y = prod y x)
    {fake real : RowMetadata.Children} (hf : RowMetadata.Contract fake)
    (hr : RowMetadata.Contract real) (w d : Nat) (t : DType)
    (count a b given : Nat) (supplied : Bool) (first next : Recipe)
    (k : Op → List Nat → Blocks V → Blocks V)
    (hk : Contract k (padAlign a b given supplied first next).2)
    (x u y v : Blocks V)
    (ok : ValidConfig count (x.map List.length) a given supplied first)
    (hu : x.map List.length = u.map List.length)
    (hv : y.map List.length = v.map List.length)
    (hy : y.map List.length =
      (x.map List.length).map (trimSize (trimAlign a b given supplied first next).2)) :
    let sizes := x.map List.length
    let pads := y.map List.length
    let same := sizes == pads
    let p := padPlan same true true
    let r := trimPlan same true true
    let forward := k p.1 sizes x
    let back := k r.2 sizes x
    let saved := if same then none else some (sizes, pads, true)
    let src := layout sizes w d t
    let dst := layout (forward.map List.length) w d t
    padAccepts count sizes ∧ trimAccepts count sizes ∧
    forward.map List.length = pads ∧ k r.1 sizes forward = x ∧ k p.2 sizes back = x ∧
    HasDerivAt (fun z => pairing prod (k p.1 sizes (shift z x u)) y)
      (pairing prod u (k p.2 sizes y)) 0 ∧
    HasDerivAt (fun z => pairing prod (k r.1 sizes (shift z y v)) x)
      (pairing prod v back) 0 ∧
    both fake sizes pads w d t = both real sizes pads w d t ∧
    both real sizes pads w d t = (⟨dst, saved, src⟩, ⟨src, saved, dst⟩) := by
  let align := (padAlign a b given supplied first next).2
  let same := x.map List.length == y.map List.length
  have gates := (valid_iff_python _ _ a b given supplied first next).mp ok
  have agree : (trimAlign a b given supplied first next).2 = align := by
    rw [(cached a b given supplied first next).2]
    unfold align
    rw [(cached a b given supplied first next).1]
  rw [agree] at hy
  have sizes : (k (padPlan same true true).1 (x.map List.length) x).map List.length =
      y.map List.length := by
    rw [(routes same true true).1]
    cases hs : same
    · exact (congrArg (List.map List.length) (hk.pad x)).trans
        ((row_counts align gates.2.2.1 x).trans hy.symm)
    · rw [show (if true then Op.identity else .pad) = .identity by rfl]
      rw [hk.identity]
      exact beq_iff_eq.mp hs
  have inverse := forward_backward k align hk x same true true
  have deriv := directional prod linear symm zero k align hk x u y y v hu hv same
  refine ⟨gates.1, gates.2.1, sizes, inverse.1, inverse.2 rfl,
    deriv.1, deriv.2, ?_, ?_⟩
  · rw [descriptors hf, descriptors hr]
  · rw [sizes]
    exact descriptors hr _ _ _ _ _

#print axioms public_pair
#print axioms cached
#print axioms valid_iff_python
#print axioms same_iff
#print axioms grouped_alignment
#print axioms mx_one_row
end RowLayout
