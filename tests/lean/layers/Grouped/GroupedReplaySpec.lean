-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedQuantized

namespace GroupedReplay
structure Control where
  cache : Bool
  first : Bool
  enabled : Bool
  capturing : Bool
  supplied : Bool
  skip : Bool
  dx : Bool
  high : Bool
  dequant : Bool

structure Pair (X Y W : Type) where
  first : List Y
  columns : Bool
  afterFirst : Option W
  overwrite : Bool
  y : List Y
  dx : Option (List X)
  cache : Option W
  dw : Option W
end GroupedReplay
