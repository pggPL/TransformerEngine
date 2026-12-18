-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedQuantized

namespace GroupedDispatch

structure Directions (X Y W : Type) extends GroupedQuantized.Quantizers X Y W where
  xc : List X → List X
  gc : List Y → List Y
  wc : W → W

structure Flags where
  bias : Bool
  dx : Bool
  dw : Bool
  save : Bool
  high : Bool
  dequant : Bool

structure Products (X Y W : Type) where
  y : List Y
  dx : Option (List X)
  dw : Option W
  db : Option Y

end GroupedDispatch
