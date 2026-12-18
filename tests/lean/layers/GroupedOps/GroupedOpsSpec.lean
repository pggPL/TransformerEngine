-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Std

namespace GroupedOps

structure Config where
  bias : Bool
  scaled : Bool
  dw : Bool
  db : Bool
  fuse : Bool
  overwrite : Bool
  graph : Bool

structure Params (X Y W S : Type) where
  x : List X
  g : List Y
  w : W
  b : Y
  scales : List S
  main : W

structure Kernels (X Y W S : Type) where
  tn : W → List X → Option Y → Option (List S) → List Y
  nn : W → List Y → List X
  nt : List X → List Y → W
  db : List Y → Option (List S) → Y
  ds : List Y → Y → List S
  mul : Y → S → Y

structure Result (X Y W S : Type) where
  y : List Y
  dx : List X
  dw : Option W
  db : Option Y
  ds : Option (List S)
  main : W

end GroupedOps
