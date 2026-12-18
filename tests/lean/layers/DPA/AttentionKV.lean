-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedAttentionKV

namespace AttentionKV
open LinearMeta

def expected (d : Dims) (dev : Nat) : Report :=
  let make := fun shape => Tensor.mk (dense shape) (.data d.dtype) dev 0
  let packed := make [d.t, d.heads, d.width]
  let padded := make [d.b, d.s, d.heads, d.width]
  let cu : Tensor := ⟨dense [d.b + 1], .i32, d.input, 0⟩
  let backward := make [d.s, d.b, d.heads, 3 * d.width]
  let strides := backward.layout.strides
  { copy := none
    pack := packed
    unpack := padded
    toPadded := ⟨padded, [cu], [d.t], [some packed, none, none, none]⟩
    toPacked := ⟨packed, [cu], [d.b, d.s], [some padded, none, none]⟩
    fwd := make [3, d.b, d.s, d.heads, d.width]
    bwd := backward
    split := [0, 1, 2].map fun i => { padded with offset := i * padded.layout.shape.prod }
    gradViews := [0, 1, 2].map fun i =>
      ⟨⟨[d.s, d.b, d.heads, d.width], strides⟩, .data d.dtype, dev, i * d.width⟩ }

theorem cache_mutation (d : Dims) :
    declared = [2, 3] ∧ written = declared ∧
    (fake d).copy = none ∧ (real d).copy = none := by
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem real_metadata (d : Dims) : real d = expected d d.current := by
  have split : 3 * d.width / 3 = d.width := by omega
  simp only [real, split, Nat.add_sub_cancel]
  rfl

theorem fake_metadata (d : Dims) : fake d = expected d d.input := by
  have split : 3 * d.width / 3 = d.width := by omega
  simp only [fake, split, Nat.add_sub_cancel]
  rfl

theorem fake_real (d : Dims) : fake d = real d ↔ d.input = d.current := by
  rw [fake_metadata, real_metadata]
  exact ⟨fun h => congrArg (fun r => r.fwd.device) h, congrArg (expected d)⟩

theorem inverse_gradient (d : Dims) :
    (real d).toPadded.grads = [some (real d).pack, none, none, none] ∧
    (real d).toPacked.grads = [some (real d).unpack, none, none] ∧
    (real d).toPadded.saved = (real d).toPacked.saved := by
  rw [real_metadata]
  exact ⟨rfl, rfl, rfl⟩

#print axioms cache_mutation
#print axioms real_metadata
#print axioms fake_metadata
#print axioms fake_real
#print axioms inverse_gradient
end AttentionKV
