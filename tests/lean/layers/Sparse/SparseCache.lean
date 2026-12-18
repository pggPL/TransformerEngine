-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSparseCache

namespace Sparse.Cache
variable {α : Type} (freq : Bool → Nat → α) (old : Option (Table α))
  (seq device ratio : Nat)

private theorem views (n k : Nat) :
    (fun b : Bool => if b then View.mk true n k else View.mk false n k) =
    (fun b : Bool => View.mk b n k) := by
  funext b
  cases b <;> rfl

theorem cache_step :
    python freq old seq device ratio = expected freq old seq device ratio := by
  cases old with
  | none => simp [python, expected, views]
  | some t =>
    by_cases grow : t.capacity < seq
    · simp [python, expected, views, grow, Nat.not_le.mpr grow]
    · by_cases move : t.device = device
      · subst device
        simp [python, expected, views, grow, Nat.le_of_not_gt grow]
      · simp [python, expected, views, grow, Nat.le_of_not_gt grow, move]

theorem cache_valid (h : ∀ t, old = some t → Valid freq t) :
    let next := (python freq old seq device ratio).state
    Valid freq next ∧ seq ≤ next.capacity ∧ next.device = device := by
  rw [cache_step]
  cases old with
  | none => simp [expected, Valid]
  | some t =>
    have hv := h t rfl
    by_cases fit : seq ≤ t.capacity
    · exact by simpa [expected, fit, Valid] using hv
    · simp [expected, fit, Valid]

theorem cache_reuse (h : ∀ t, old = some t → Valid freq t)
    (len : Nat) (hle : len ≤ seq) :
    let first := python freq old seq device ratio
    let next := python freq (some first.state) len device ratio
    next.built = false ∧ next.moved = false ∧ next.state = first.state := by
  obtain ⟨_,cap,dev⟩ := cache_valid freq old seq device ratio h
  dsimp only
  rw [cache_step freq (some _)]
  generalize (python freq old seq device ratio).state = t at cap dev ⊢
  cases t
  simp_all [expected, Nat.le_trans hle cap]

theorem block_read (h : ∀ t, old = some t → Valid freq t)
    (hr : 0 < ratio) (s : Bool) (i : Nat) (hi : i < seq / ratio) :
    let result := python freq old seq device ratio
    let view := result.block s
    i * view.step < view.stop ∧ view.stop ≤ seq ∧
    result.state.values view.sine (i * view.step) = freq s (i * ratio) := by
  obtain ⟨hv, cap, _⟩ := cache_valid freq old seq device ratio h
  have within := Nat.mul_lt_mul_of_pos_right hi hr
  have bound := Nat.div_mul_le_self seq ratio
  have view : (python freq old seq device ratio).block s =
      ⟨s, seq / ratio * ratio, ratio⟩ := by
    rw [cache_step]
    cases old <;> simp [expected] <;> split <;> rfl
  dsimp only
  rw [view]
  exact ⟨within,bound,hv s _ (Nat.lt_of_lt_of_le within (Nat.le_trans bound cap))⟩

theorem precision_preserved (cast : α → α) :
    transfer old device cast = old.map (fun t => { t with device }) := by
  cases old <;> rfl

theorem hit_after_cast (cast : α → α) (t : Table α) (fits : seq ≤ t.capacity) :
    let lookup := python freq (transfer (some t) device cast) seq device ratio
    lookup.built = false ∧ lookup.moved = false ∧ lookup.state.values = t.values := by
  rw [precision_preserved, cache_step]
  simp [expected, fits]

#print axioms precision_preserved
#print axioms hit_after_cast
#print axioms cache_step
#print axioms cache_valid
#print axioms cache_reuse
#print axioms block_read

end Sparse.Cache
