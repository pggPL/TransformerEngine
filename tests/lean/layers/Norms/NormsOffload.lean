-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedNormsOffload

namespace NormOffload

theorem dispatch (c : Config) :
    let custom := c.compile && !c.active
    let rejected := c.train && c.active && c.legacy && c.debug
    let saved := if c.train && !rejected then 2 + c.layer.toNat else 0
    run c = ⟨rejected, custom, c.train && custom, saved,
      if c.active && c.legacy then saved else 0⟩ := by
  rcases c with ⟨_ | _, _ | _, _ | _, _ | _, _ | _, _ | _⟩ <;> rfl

#print axioms dispatch
end NormOffload
