-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedActivationsRecipes

namespace ActivationBlocks
open LinearMeta

theorem metadata (c : Config) (d : Dims) : real c d = fake c d := by rfl

def storage : Slot → Option (LinearMeta.Format × Quantizer)
  | .quantized _ _ _ fmt q _ => some (fmt,q)
  | _ => none

def recipe : Format → LinearMeta.Format
  | .block1 | .block2Weight | .block2Input | .block2Grad => .float8_blockwise
  | .mx8 => .mxfp8
  | .mx4 => .mxfp4
  | _ => .nvfp4

def interleaved : Op → Bool
  | .SwiGLU | .SiTUGLU | .ClampedSwiGLU => true
  | _ => false

set_option maxHeartbeats 1500000 in
theorem formats (c : Config) (d : Dims) :
    storage (real c d).out = some (recipe c.format, .output) ∧
    storage (real c d).dx = (if c.blocks && interleaved c.op then none
      else some (recipe c.format, .gradInput)) ∧
    storage (real c d).saved = (if c.cache then some (.current, .input) else none) := by
  rcases c with ⟨s,a,_,b,o,f⟩
  refine ⟨?_,?_,?_⟩
  · cases o <;> cases f <;> rfl
  · cases b <;> cases o <;> cases f <;> rfl
  · cases s <;> cases a <;> rfl

#print axioms metadata
#print axioms formats
end ActivationBlocks
