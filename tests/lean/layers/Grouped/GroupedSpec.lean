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

structure Params (e : Nat) (Y W : Type) where
  weight : Fin e → W
  bias : Fin e → Y
  main : Fin e → W
  old : Fin e → W

structure Packed (e : Nat) (X Y W : Type) extends Params e Y W where
  x : List X
  g : List Y
  sizes : Fin e → Nat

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

variable {e : Nat} {X Y W A : Type}

def cat (xs : Fin e → List A) := (List.ofFn xs).flatten

def cut (p : Packed e X Y W) (xs : List A) (i : Fin e) : List A :=
  let offset := ((List.ofFn p.sizes).take i.val).sum
  (xs.drop offset).take (p.sizes i)

end TEGrouped
