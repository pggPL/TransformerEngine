-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata

namespace RowMetadata
open LinearMeta

structure Children where
  alloc : Nat → Nat → DType → Nat → Slot
  view : Slot → Slot
  contiguous : Slot → Slot
  pad : Slot → Slot → Slot
  trim : Slot → Slot → Slot

structure Contract (k : Children) : Prop where
  alloc : ∀ r w t d, k.alloc r w t d = .plain (dense [r, w]) t d
  pad : ∀ x out, k.pad x out = out
  trim : ∀ x out, k.trim x out = out

structure Report where
  out : Slot
  saved : Option (List Nat × List Nat × Bool)
  dx : Slot

end RowMetadata
