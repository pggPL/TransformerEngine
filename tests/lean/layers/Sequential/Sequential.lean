-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSequential

namespace TESequential
variable {A B T : Type}

private theorem push (gs : List (Group A B)) (op : Op A B) :
    (pyPush gs op).reverse.flatMap expand = gs.reverse.flatMap expand ++ [op] := by
  cases gs with
  | nil => cases op <;> rfl
  | cons g gs => cases g <;> cases op <;> simp [pyPush, expand]

private theorem grouped (ops : List (Op A B)) (gs : List (Group A B)) :
    (ops.foldl pyPush gs).reverse.flatMap expand = gs.reverse.flatMap expand ++ ops := by
  induction ops generalizing gs with
  | nil => simp
  | cons op ops ih => rw [List.foldl_cons, ih, push, List.append_assoc]; rfl

theorem order_preserved (ops : List (Op A B)) : (pyGroups ops).flatMap expand = ops := by
  simpa [pyGroups] using grouped ops []

private theorem packed_push (gs : List (Group A B)) (op : Op A B) (h : packed gs) :
    packed (pyPush gs op) := by
  cases gs with
  | nil => cases op <;> simp [pyPush, packed]
  | cons g gs => cases g <;> cases op <;> simp_all [pyPush, packed]

theorem maximal_groups (ops : List (Op A B)) : packed (pyGroups ops).reverse := by
  have aux (gs : List (Group A B)) (h : packed gs) : packed (ops.foldl pyPush gs) := by
    induction ops generalizing gs with
    | nil => exact h
    | cons op ops ih => exact ih _ (packed_push _ _ h)
  simpa [pyGroups] using aux [] trivial

private theorem nonempty (gs : List (Group A B)) (h : packed gs)
    (ops : List A) (mem : Sum.inl ops ∈ gs) : ops ≠ [] := by
  induction gs with
  | nil => simp at mem
  | cons g gs ih =>
    cases g with
    | inr _ => exact ih h (by simpa using mem)
    | inl a =>
      simp at mem
      rcases mem with rfl | mem
      · exact h.1
      · exact ih h.2.2 mem

def frame (s : State T) (xs ys : List T) : State T :=
  ⟨s.x, s.inputs ++ xs, ys ++ s.outputs⟩

private theorem framed (m : Model A B T) (ops : List (Op A B)) (s : State T)
    (xs ys : List T) (h : need m ops ≤ s.inputs.length) :
    eval m ops (frame s xs ys) = frame (eval m ops s) xs ys ∧
    (eval m ops s).inputs = s.inputs.drop (need m ops) := by
  induction ops generalizing s with
  | nil => simp [eval, need]
  | cons op ops ih =>
    cases op with
    | inr b =>
      simp [need] at h
      simpa [eval, frame, advance, need] using ih (advance m s (.inr b)) (by simpa [advance, need])
    | inl a =>
      have bound : m.arity a + need m ops ≤ s.inputs.length := by simpa [need] using h
      have ha : m.arity a ≤ s.inputs.length := by omega
      obtain ⟨eq, rest⟩ := ih (advance m s (.inl a)) (by simp [advance]; omega)
      simpa [eval, frame, advance, need, List.take_append_of_le_length ha,
        List.drop_append_of_le_length ha, List.append_assoc] using And.intro eq rest

variable {p : Children A B T} {m : Model A B T}

private theorem one (h : Contracts p m) (g : Group A B) (s : State T)
    (valid : ∀ ops, g = .inl ops → ops ≠ [])
    (enough : need m (expand g) ≤ s.inputs.length) :
    pyStep p s g = eval m (expand g) s := by
  cases g with
  | inr b => simp [pyStep, eval, expand, advance, h.plain]
  | inl ops =>
    have ne := valid ops rfl
    have arity := h.arity ops ne
    have bound : p.arity ops ≤ s.inputs.length := by rwa [arity]
    have len : (s.inputs.take (p.arity ops)).length = p.arity ops :=
      by simp [Nat.min_eq_left bound]
    have run := h.fused ops s.x _ ne len
    obtain ⟨eq, rest⟩ := framed m (expand (.inl ops)) ⟨s.x, s.inputs.take (p.arity ops), []⟩
      (s.inputs.drop (p.arity ops)) s.outputs (by simp [arity, enough, Nat.min_eq_left])
    simp only [← arity, List.drop_take_self] at rest
    cases s
    simp [frame, rest] at eq
    rw [eq]
    simp only [pyStep, run]
    split <;> simp_all

private theorem groups_correct (h : Contracts p m) (gs : List (Group A B)) (s : State T)
    (valid : ∀ ops, Sum.inl ops ∈ gs → ops ≠ [])
    (enough : need m (gs.flatMap expand) ≤ s.inputs.length) :
    gs.foldl (pyStep p) s = eval m (gs.flatMap expand) s := by
  induction gs generalizing s with
  | nil => rfl
  | cons g gs ih =>
    have bound : need m (expand g) + need m (gs.flatMap expand) ≤ s.inputs.length :=
      by simpa [need] using enough
    have hg : need m (expand g) ≤ s.inputs.length := by omega
    rw [List.foldl_cons, one h _ _ (fun os eq => valid os (by simp [eq])) hg,
      ih _ (fun os mem => valid os (List.mem_cons_of_mem _ mem)), List.flatMap_cons]
    · simp [eval]
    · rw [(framed m (expand g) s [] [] hg).2, List.length_drop]
      omega

theorem sequential_correct (h : Contracts p m) (ops : List (Op A B)) (s : State T)
    (enough : need m ops ≤ s.inputs.length) :
    pyForward p ops s = eval m ops s := by
  rw [pyForward, groups_correct h _ _
    (fun os mem => nonempty _ (maximal_groups ops) os (by simpa)), order_preserved]
  rwa [order_preserved]

#print axioms order_preserved
#print axioms maximal_groups
#print axioms sequential_correct
end TESequential
