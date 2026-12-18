-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Std

namespace TEGrouped

structure Config where
  bias : Bool
  ret : Bool
  dx : Bool
  dw : Bool
  delay : Bool
  fuse : Bool
  first : Bool
  overwrite : Bool
  prior : Bool
  save : Bool
  grouped : Bool

structure Params (Y W : Type) where
  weight : Fin 3 → W
  bias : Fin 3 → Y
  main : Fin 3 → W
  old : Fin 3 → W

structure Packed (X Y W : Type) extends Params Y W where
  x : List X
  g : List Y
  sizes : Fin 3 → Nat

structure Kernels (X Y W : Type) where
  fwd : W → List X → Option Y → List Y
  dx : W → List Y → List X
  dw : List X → List Y → W
  db : List Y → Y
  reduce : List Y → Y
  groupedDb : List Y → Y

structure Result (X Y W : Type) where
  y : List Y
  returned : Option (List (Option Y))
  dx : Option (List X)
  dw : List (Option W)
  db : List (Option Y)
  queued : Nat
  main : List W
  grad : List (Option W)

variable {X Y W A : Type}

def cut (p : Packed X Y W) (xs : List A) (i : Fin 3) : List A :=
  let offset := if i = 0 then 0 else if i = 1 then p.sizes 0 else p.sizes 0 + p.sizes 1
  (xs.drop offset).take (p.sizes i)

end TEGrouped
