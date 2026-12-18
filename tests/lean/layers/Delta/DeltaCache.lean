-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedDeltaCache

namespace Delta.Cache

def Compatible (a b : Request) (l : Layout) (explicit inference : Bool) : Prop :=
  a.device = b.device ∧ a.size = b.size ∧ a.rank = b.rank ∧
  a.mode = b.mode ∧ a.stream = b.stream ∧
  (explicit → a.index = b.index ∧ (¬inference → a.version = b.version)) ∧
  match l with
  | .thd => a.tokens = b.tokens ∧ a.heads = b.heads
  | _ => a.batch = b.batch ∧ a.length = b.length

theorem key_iff (a b : Request) (l : Layout) (explicit inference : Bool)
    (valid : l = .thd → explicit) :
    key a l explicit inference = key b l explicit inference ↔
      Compatible a b l explicit inference := by
  cases l <;> cases explicit <;> cases inference <;>
    simp [key, Compatible] at valid ⊢ <;> grind

def family : List Part → Option (Layout × Bool × Bool)
  | .layout l :: .shape _ _ :: _ :: .unversioned :: _ => some (l,true,true)
  | .layout l :: .shape _ _ :: _ => some (l,true,false)
  | .layout l :: .nat _ :: _ => some (l,false,false)
  | _ => none

theorem classify (r : Request) (l : Layout) (explicit inference : Bool)
    (valid : l = .thd → explicit) :
    family (key r l explicit inference) = some (l, explicit, explicit && inference) := by
  cases l <;> cases explicit <;> cases inference <;> simp [key,family] at valid ⊢

theorem same_family (a b : Request) (l m : Layout) (e f i j : Bool)
    (va : l = .thd → e) (vb : m = .thd → f)
    (matchKey : key a l e i = key b m f j) :
    l = m ∧ e = f ∧ (e → i = j) := by
  have h := congrArg family matchKey
  rw [classify _ _ _ _ va, classify _ _ _ _ vb] at h
  simp at h
  grind

theorem lookup (explicit inference hit shared : Bool) :
    access explicit inference hit shared =
      if explicit && inference then ⟨.build,false,false⟩
      else if hit then ⟨.module,false,false⟩
      else if shared then ⟨.shared,true,false⟩
      else ⟨.build,true,true⟩ := by
  cases explicit <;> cases inference <;> cases hit <;> cases shared <;> rfl

theorem reuse_iff (a moduleEntry sharedEntry : Request) (l : Layout)
    (explicit inference hit shared : Bool) (valid : l = .thd → explicit)
    (moduleKey : hit ↔ key a l explicit inference = key moduleEntry l explicit inference)
    (sharedKey : shared ↔ key a l explicit inference = key sharedEntry l explicit inference) :
    (access explicit inference hit shared).origin ≠ .build ↔
      ¬(explicit ∧ inference) ∧
      (Compatible a moduleEntry l explicit inference ∨
       Compatible a sharedEntry l explicit inference) := by
  rw [← key_iff _ _ _ _ _ valid, ← key_iff _ _ _ _ _ valid, ← moduleKey, ← sharedKey]
  cases explicit <;> cases inference <;> cases hit <;> cases shared <;> simp [access]

theorem invalidate_version (a old : Request) (l : Layout) (hit shared : Bool)
    (moduleKey : hit ↔ key a l true false = key old l true false)
    (updated : a.version ≠ old.version) :
    (access true false hit shared).origin ≠ .module := by
  rw [key_iff _ _ _ _ _ (by simp)] at moduleKey
  have miss : hit = false := by simp [Compatible] at moduleKey; grind
  cases shared <;> simp [miss,access]

def needed (c : Flags) :=
  [0,1,2,3,4].any c.tokenGrad || (c.initial && c.stateGrad)

theorem graph (c : Flags) :
    dispatch c =
      if c.fragments && !c.spans && !c.initial && !c.final then .ordinary
      else .parallel (c.train && needed c) := by
  simp [dispatch, needed]
  grind (splits := 18)

#print axioms key_iff
#print axioms same_family
#print axioms lookup
#print axioms reuse_iff
#print axioms invalidate_version
#print axioms graph
end Delta.Cache
