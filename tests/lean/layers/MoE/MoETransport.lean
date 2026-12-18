-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMoETransport

namespace MoE.Transport
open MoE.Check

theorem transport (d : Dims) (send receive : Bool) :
    real d send receive = expected d false send receive ∧
    fake d send receive = real d send receive ∧
    eager d send receive = expected d true send receive := by
  cases send <;> cases receive <;> exact ⟨rfl,rfl,rfl⟩

theorem slots_agree (d : Dims) (send receive : Bool) :
    {eager d send receive with dynamicRows := false} = real d send receive := by
  obtain ⟨r, _, e⟩ := transport d send receive
  rw [r,e]
  rfl

#print axioms transport
#print axioms slots_agree

end MoE.Transport
