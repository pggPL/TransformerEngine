-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import ExtractedMLA

namespace MLA

theorem projection_correct {T : Type} {o : Ops T} {s : Model T} (h : Contracts o s)
    (a : Input T) (fp8 centered fuse delay : Bool) :
    extracted o a fp8 centered fuse delay = reference s a fp8 centered fuse delay := by
  simp only [extracted, reference, h.norm, h.stat, h.project, h.rotateBack, h.linearBack, h.normBack]

#print axioms projection_correct
end MLA
