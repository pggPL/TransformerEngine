-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace MoE.Window

inductive Action where
  | reuse | direct | reject | allocate

structure Key where
  shape : Nat × Nat
  dtype : Nat
  deriving DecidableEq

def rounded (x m : Nat) := (x + (m - 1)) / m * m
def scales (rows hidden : Nat) := rounded rows 128 * rounded ((hidden + 31) / 32) 4
def Fits (rows hidden availableData availableScales : Nat) :=
  rows * hidden ≤ availableData ∧ scales rows hidden ≤ availableScales

end MoE.Window
