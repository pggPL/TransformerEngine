-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedGroupedOpsMixed

namespace GroupedOps.Mixed

theorem admission (c : Flags) (warm : Bool) :
    accepted c warm ↔ warm ∨ c.first = c.second := by
  cases warm <;> cases a : c.first <;> cases b : c.second <;> simp [accepted,a,b]

variable {W : Type} [Add W]

def delivered (c : Flags) (old delta : W) : Option W × W :=
  let written := actual c old delta
  let direct := if c.second then written.returned else none
  (written.explicit.orElse (fun _ => direct), written.main)

def expected (c : Flags) (old delta : W) : Option W × W :=
  (if c.second && !c.fuse then some delta else none,
   if c.second && c.fuse then if c.replace1 then delta else old + delta else old)

def Compatible (c : Flags) : Prop :=
  (c.second → c.first) ∧ ((c.delayed ∨ c.fuse) → c.first → c.second) ∧
  (c.fuse → c.second → c.replace0 = c.replace1)

theorem correct (c : Flags) (ok : Compatible c) (old delta : W) :
    delivered c old delta = expected c old delta := by
  obtain ⟨_,d,f,p,q,r,s⟩ := c
  cases d <;> cases f <;> cases p <;> cases q <;>
    simp [delivered,actual,expected,Compatible] at ok ⊢ <;> simp [ok]

theorem compatible_iff (c : Flags) :
    (∀ old delta : Int, delivered c old delta = expected c old delta) ↔ Compatible c := by
  refine ⟨fun h => ?_, fun h => correct c h⟩
  have check := h 2 1
  obtain ⟨_,d,f,p,q,r,s⟩ := c
  cases d <;> cases f <;> cases p <;> cases q <;> cases r <;> cases s <;>
    simp [delivered,actual,expected,Compatible] at check ⊢

theorem fresh_iff (c : Flags) (valid : accepted c false) :
    (∀ old delta : Int, delivered c old delta = expected c old delta) ↔
      (c.fuse → c.second → c.replace0 = c.replace1) := by
  rw [compatible_iff]
  simp [admission] at valid
  simp [Compatible,valid]

def flags (first second delayed fuse replace0 replace1 : Bool) : Flags :=
  ⟨false,delayed,fuse,first,second,replace0,replace1⟩

theorem overwrite :
    let c := flags true true false true false true
    accepted c false ∧ delivered c (1 : Int) 1 = (none,2) ∧ expected c (1 : Int) 1 = (none,1) :=
  ⟨rfl,rfl,rfl⟩

theorem missing :
    let c := flags false true false false false false
    ¬accepted c false ∧ accepted c true ∧
      delivered c (1 : Int) 1 = (none,1) ∧ expected c (1 : Int) 1 = (some 1,1) :=
  ⟨by decide,rfl,rfl,rfl⟩

theorem frozen :
    let c := flags true false false false false false
    accepted c true ∧ delivered c (1 : Int) 1 = (none,1) ∧
      delivered {c with delayed := true} (1 : Int) 1 = (some 1,1) ∧
      delivered {c with fuse := true} (1 : Int) 1 = (none,2) :=
  ⟨rfl,rfl,rfl,rfl⟩

variable {n : Nat}

def slot (graph delayed fuse : Bool) (train reset : Fin (n+1) → Bool) (i : Fin (n+1)) : Flags :=
  ⟨graph,delayed,fuse,train 0,train i,reset 0,reset i⟩

theorem list_iff (graph delayed fuse : Bool) (train reset : Fin (n+1) → Bool)
    (run : (Fin (n+1) → Int) → (Fin (n+1) → Int) → Fin (n+1) → Option Int × Int)
    (pointwise : ∀ old delta i, run old delta i =
      delivered (slot graph delayed fuse train reset i) (old i) (delta i)) :
    (∀ old delta, List.ofFn (run old delta) =
      List.ofFn (fun i => expected (slot graph delayed fuse train reset i) (old i) (delta i))) ↔
      (∀ i, train i → train 0) ∧
      ((delayed ∨ fuse) → train 0 → ∀ i, train i) ∧
      (fuse → train 0 → ∀ i, reset 0 = reset i) := by
  have localRule :
      (∀ old delta, List.ofFn (run old delta) =
        List.ofFn (fun i => expected (slot graph delayed fuse train reset i) (old i) (delta i))) ↔
      ∀ i, Compatible (slot graph delayed fuse train reset i) := by
    constructor
    · intro h i
      apply (compatible_iff _).mp
      intro old delta
      have atIndex := congrArg (fun xs => xs[i.val]?) (h (fun _ => old) (fun _ => delta))
      simpa only [List.getElem?_ofFn,dite_eq_left i.isLt,Option.some.injEq,pointwise] using atIndex
    · intro h old delta
      apply congrArg List.ofFn
      funext i
      rw [pointwise,correct _ (h i)]
  rw [localRule]
  simp only [Compatible,slot]
  grind

#print axioms admission
#print axioms correct
#print axioms compatible_iff
#print axioms fresh_iff
#print axioms overwrite
#print axioms missing
#print axioms frozen
#print axioms list_iff
end GroupedOps.Mixed
