-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedCorrectness
import GroupedQuantized

namespace GroupedInference

structure Plain (Y : Type) where
  y : List Y
  returned : Option (List (Option Y))
  out : GroupedMetadata.Slot
  returnedSlots : List GroupedMetadata.Slot
  saved : Bool

structure Flags where
  cache : Bool
  first : Bool
  present : Bool
  columns : Bool
  recompute : Bool
  phase : Bool
  dx : Bool
  bias : Bool
  high : Bool
  dequant : Bool

structure Result (Y W : Type) where
  y : List Y
  cache : Option W
  column : Bool
  out : GroupedMetadata.Slot
  saved : Bool

end GroupedInference
