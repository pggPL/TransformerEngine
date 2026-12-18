-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedConversionsDelayed

namespace QuantizeDelayed

def requested (c : Call) : Update :=
  ⟨if c.long then 4 else 2, c.long == c.oldLong, c.hybrid, c.margin⟩

theorem history (c : Call) :
    (update c).length = (requested c).length ∧
    ((update c).reused = true ↔ c.oldLong = c.long) := by
  cases a : c.oldLong <;> cases b : c.long <;> simp [requested, update, a, b]

theorem fresh_iff (c : Call) :
    update c = requested c ↔ c.oldHybrid = c.hybrid ∧ c.oldMargin = c.margin := by
  cases a : c.oldLong <;> cases b : c.long <;>
    simp [requested, update, a, b]

theorem margin_counterexample :
    let c : Call := ⟨false,false,true,false,false,true,true⟩
    (update c).margin = false ∧ (requested c).margin = true := by decide

#print axioms history
#print axioms fresh_iff
#print axioms margin_counterexample

end QuantizeDelayed
