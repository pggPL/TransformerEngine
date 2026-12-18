-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedElementwiseRecipes

namespace BiasBlocks
open LinearMeta

theorem metadata (c : Config) (d : Dims) : real c d = fake c d := by rfl

def storage : Slot → Bool
  | .quantized _ _ _ _ .gradInput _ => true
  | _ => false

theorem quantized (c : Config) (d : Dims) :
    storage (fake c d).dx = (!c.vector && !c.override) := by
  rcases c with ⟨a,b,v,o,f⟩
  cases a <;> cases b <;> cases v <;> cases o <;> first | rfl | cases f <;> rfl

#print axioms metadata
#print axioms quantized
end BiasBlocks
