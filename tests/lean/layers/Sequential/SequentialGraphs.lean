-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedSequentialGraphs

namespace SequentialGraphs

def active (c : Cache) := c.saved.getD c.current

def specification (c : Cache) : Edit → Cache × Option Bool
  | .assign b => (⟨b, c.saved⟩, none)
  | .index b => (⟨b, none⟩, none)
  | .reset => (⟨c.current, none⟩, none)
  | .call => (⟨c.current, some (active c)⟩, some (active c))

theorem caching (c : Cache) (e : Edit) : transition c e = specification c e := by
  rcases c with ⟨b, _ | s⟩
  · cases b <;> cases e <;> first | rfl | rename_i d; cases d <;> rfl
  · cases b <;> cases s <;> cases e <;> first | rfl | rename_i d; cases d <;> rfl

def ideal (x e g s : Int) (add : Bool) : Result :=
  ⟨if add then x + e else x, x, g + s, if add then some g else none⟩

theorem single (x e g s : Int) (b : Bool) : result x e g s b = ideal x e g s b := by
  cases b <;> simp [result, ideal, Int.add_comm]

theorem agrees_iff (c : Cache) (x e g s : Int) :
    (transition c .call).2.map (result x e g s) = some (ideal x e g s c.current) ↔
      active c = c.current := by
  rw [caching]
  simp only [specification, Option.map_some, single]
  cases active c <;> cases c.current <;> simp [ideal]

structure Frame where
  generation : Nat
  add : Bool
  x : Int
  extra : Int
  g : Int
  side : Int

def observe (t : Frame) := result t.x t.extra t.g t.side t.add

structure State where
  cache : Cache
  extra : Int
  generation : Nat
  tape : List Frame

inductive Event where
  | edit (op : Edit) (x g side : Int)
  | write (extra : Int)

def step (s : State) : Event → State
  | .write value => {s with extra := value, generation := s.generation + 1}
  | .edit op x g side =>
    let (cache, saved) := transition s.cache op
    match saved with
    | none => {s with cache}
    | some add => ⟨cache, s.extra, s.generation, ⟨s.generation, add, x, s.extra, g, side⟩ :: s.tape⟩

theorem snapshot (s : State) (x g side : Int) :
    (step s (.edit .call x g side)).tape =
      ⟨s.generation, active s.cache, x, s.extra, g, side⟩ :: s.tape := by
  simp [step, caching, specification]

theorem preserved (s : State) (es : List Event) :
    ∃ later, (es.foldl step s).tape = later ++ s.tape := by
  induction es generalizing s with
  | nil => exact ⟨[], rfl⟩
  | cons e es ih =>
    obtain ⟨later, h⟩ := ih (step s e)
    rw [List.foldl_cons, h]
    cases e with
    | write v => exact ⟨later, rfl⟩
    | edit op x g side =>
      cases op with
      | call =>
        rw [snapshot]
        exact ⟨later ++ [_], by rw [List.append_assoc]; rfl⟩
      | _ => exact ⟨later, by simp [step, caching, specification]⟩

def gradients : List Frame → Int × Int
  | [] => (0,0)
  | f :: fs =>
    let d := observe f
    let a := gradients fs
    (d.dx + a.1, d.de.getD 0 + a.2)

theorem any_order {xs ys : List Frame} (h : xs.Perm ys) : gradients xs = gradients ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [gradients, ih]
  | swap => simp only [gradients, Prod.mk.injEq]; constructor <;> omega
  | trans _ _ a b => exact a.trans b

def direction (dx de : Int) : List Frame → Int
  | [] => 0
  | f :: fs => f.g * (if f.add then dx + de else dx) + f.side * dx + direction dx de fs

theorem adjoint (dx de : Int) (tape : List Frame) :
    direction dx de tape = (gradients tape).1 * dx + (gradients tape).2 * de := by
  induction tape with
  | nil => simp [direction, gradients]
  | cons f fs ih =>
    cases a : f.add <;>
      simp [direction, gradients, observe, single, ideal, a, ih, Int.add_mul, Int.mul_add] <;> omega

def scenario (change : Edit) :=
  let init : State := ⟨⟨true, none⟩, 2, 0, []⟩
  let ops : List Event := [.edit .call 1 1 4, .edit change 0 0 0, .write 5,
    .edit .call 1 2 3, .edit (.index true) 0 0 0]
  let tape := (ops.foldl step init).tape
  ((tape.map (fun t => (t.generation, (observe t).out))), gradients tape)

theorem two_graphs :
    scenario (.assign false) = ([(1,6), (0,3)], (10,3)) ∧
    scenario (.index false) = ([(1,1), (0,3)], (10,1)) := by decide

#print axioms caching
#print axioms single
#print axioms agrees_iff
#print axioms snapshot
#print axioms preserved
#print axioms any_order
#print axioms adjoint
#print axioms two_graphs

end SequentialGraphs
