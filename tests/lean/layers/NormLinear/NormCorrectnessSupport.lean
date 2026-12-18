-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace NormMeta

structure Layout where
  shape : List Nat
  strides : List Nat
  deriving DecidableEq

def strides : List Nat → List Nat
  | [] => []
  | _ :: rest => (rest.map (max 1)).prod :: strides rest

def strided := Layout.mk
def dense (shape : List Nat) := strided shape (strides shape)

structure Buffer where
  name : String
  layout : Layout
  dtype : String
  device : String
  deriving DecidableEq

def leaf := Buffer.mk

inductive Meta where
  | alias (name : String)
  | tensor (layout : Layout) (dtype device : String) (role : Option String)
      (buffers : List Buffer)
  deriving DecidableEq

abbrev Slot := Option Meta
def ref (name : String) : Slot := some (.alias name)
def plain (layout : Layout) (dtype device : String) : Slot :=
  some (.tensor layout dtype device none [leaf "data" layout dtype device])
def quantized (layout : Layout) (dtype device role : String) (buffers : List Buffer) : Slot :=
  some (.tensor layout dtype device (some role) buffers)

def agree (real fake : List Slot) : Prop := real = fake

def payload : Slot → List Buffer
  | some (.tensor _ _ _ _ parts) => parts
  | _ => []

def restore (lookup : String → Slot) : Slot → Slot
  | some (.alias name) => lookup name
  | other => other

theorem boundary {real fake : List Slot} (h : agree real fake) (lookup : String → Slot) :
    real.flatMap payload = fake.flatMap payload ∧
    real.map (restore lookup) = fake.map (restore lookup) := by
  cases h
  exact ⟨rfl, rfl⟩

#print axioms boundary

end NormMeta
