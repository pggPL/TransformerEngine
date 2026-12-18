-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Grouped

namespace GroupedQuantized

structure Flags where
  cache : Bool
  first : Bool
  present : Bool
  columns : Bool
  dx : Bool
  dw : Bool
  save : Bool
  bias : Bool
  high : Bool
  dequant : Bool

structure Replay where
  cache : Bool
  recompute : Bool
  phase : Bool
  dx : Bool
  high : Bool
  dequant : Bool

structure Quantizers (X Y W : Type) where
  x : List X → List X
  g : List Y → List Y
  w : W → W
  dequantx : List X → List X
  dequantw : W → W

structure Args (X Y W : Type) where
  x : List X
  g : List Y
  w : W
  b : Y
  cached : W

structure Result (X Y W : Type) where
  y : List Y
  column : Bool
  cache : Option W
  dx : Option (List X)
  dw : Option W
  db : Option Y
  save : Bool

end GroupedQuantized
