-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace TETransformer

structure Config where
  decoder : Bool
  post : Bool
  finalNorm : Bool
  parallel : Bool
  bias : Bool
  path : Bool

structure Runtime where
  training : Bool
  fusion : Bool
  exportMode : Bool

structure Native (T : Type) where
  add : T → T → T
  dropout : Nat → Bool → T → T
  mul : T → T → T
  div : T → T → T
  floor : T → T
  rand : Nat → T
  keep : T

structure Result (T : Type) where
  out : T
  bias : T
  normalized : T

structure Children (T : Type) where
  attention : Bool → Bool → Bool → T → Result T
  cross : Bool → Bool → Bool → T → T → Result T
  mlp : Bool → Bool → T → Result T
  finish : T → T

structure Stage (T : Type) where
  norm : T → T
  core : Bool → T → T
  bias : T

structure Model (T : Type) where
  attention : Stage T
  cross : T → Stage T
  mlp : Stage T
  finish : T → T

variable {T : Type}

def Stage.project (s : Stage T) (n : Native T) (bias : Bool) (x : T) : T :=
  let y := s.core bias x
  if bias then n.add y s.bias else y

def Stage.run (s : Stage T) (n : Native T) (norm bias separate : Bool) (x : T) : Result T :=
  let q := if norm then s.norm x else x
  ⟨if separate then s.core bias q else s.project n bias q, s.bias, q⟩

structure Contracts (p : Children T) (n : Native T) (m : Model T) : Prop where
  attention : ∀ a b r x, p.attention a b r x = m.attention.run n a b r x
  cross : ∀ a b r x e, p.cross a b r x e = (m.cross e).run n a b r x
  mlp : ∀ b r x, p.mlp b r x = m.mlp.run n true b r x
  finish : ∀ x, p.finish x = m.finish x

def dropPath (n : Native T) (i : Nat) (enabled training : Bool) (x : T) : T :=
  if enabled && training then
    let mask := n.floor (n.add n.keep (n.rand i))
    n.mul (n.div x n.keep) mask
  else x

def combine (n : Native T) (t : Runtime) (i : Nat) (path : Bool) (skip delta : T) : T :=
  n.add skip (dropPath n i path t.training (n.dropout i t.training delta))

def block (s : Stage T) (n : Native T) (t : Runtime) (c : Config)
    (i : Nat) (norm path : Bool) (x : T) : T :=
  let q := if norm then s.norm x else x
  combine n t i path (if c.post then q else x) (s.project n c.bias q)

def reference (m : Model T) (n : Native T) (t : Runtime) (c : Config) (x e : T) : Option T :=
  if c.parallel then
    if c.decoder || c.post || c.finalNorm then none else
    let a := m.attention.project n c.bias (m.attention.norm x)
    let f := m.mlp.project n c.bias (m.mlp.norm x)
    some (combine n t 0 c.path x (n.add a f))
  else
    let a := block m.attention n t c 0 (!c.finalNorm) c.path x
    let h := if c.decoder then block (m.cross e) n t c 1 true false a else a
    let y := block m.mlp n t c (if c.decoder then 2 else 1) true c.path h
    some (if c.finalNorm then m.finish y else y)

end TETransformer
