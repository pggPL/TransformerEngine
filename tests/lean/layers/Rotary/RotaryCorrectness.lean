-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Rotary
import ExtractedRotaryCorrectness

namespace RotaryMetadata

theorem metadata {k : Children} (hk : Contract k) (n h d : Nat) (interleaved scaled : Bool) :
    python k n h d interleaved scaled = (tensor [h] d, tensor [n, 1, 1, h + h] d) := by
  have flat := hk.view [n, h] [n * h, 1] d (by simp)
  have matrix := hk.view [n * h, 1, 2] [n, 2 * h] d (by simp [Nat.mul_assoc, Nat.mul_comm])
  have out := hk.view [n, 2 * h] [n, 1, 1, 2 * h] d (by simp)
  cases interleaved <;> cases scaled <;>
    simp only [python, hk.range, hk.scalar, hk.outer, flat, hk.stack, matrix, hk.cat,
      ← Nat.two_mul, out]

theorem fake_real {fake real : Children} (hf : Contract fake) (hr : Contract real)
    (n h d : Nat) (interleaved scaled : Bool) :
    python fake n h d interleaved scaled = python real n h d interleaved scaled ∧
    (python real n h d interleaved scaled).1.grad = false ∧
    (python real n h d interleaved scaled).2.grad = false := by
  rw [metadata hf, metadata hr]
  exact ⟨rfl, rfl, rfl⟩

#print axioms metadata
#print axioms fake_real
end RotaryMetadata
