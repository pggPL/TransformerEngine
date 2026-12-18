-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace Sparse.Cache

structure Table (α : Type) where
  capacity : Nat
  device : Nat
  values : Bool → Nat → α

structure View where
  sine : Bool
  stop : Nat
  step : Nat

structure Result (α : Type) where
  state : Table α
  built : Bool
  moved : Bool
  token : Bool → View
  block : Bool → View

def Valid {α : Type} (freq : Bool → Nat → α) (t : Table α) :=
  ∀ s i, i < t.capacity → t.values s i = freq s i

def expected {α : Type} (freq : Bool → Nat → α) (old : Option (Table α))
    (seq device ratio : Nat) : Result α :=
  let build := Table.mk seq device freq
  let token := fun s => View.mk s seq 1
  let block := fun s => View.mk s (seq / ratio * ratio) ratio
  match old with
  | none => ⟨build,true,false,token,block⟩
  | some t =>
    if seq ≤ t.capacity then ⟨{t with device}, false, decide (t.device ≠ device), token, block⟩
    else ⟨build,true,false,token,block⟩

end Sparse.Cache
