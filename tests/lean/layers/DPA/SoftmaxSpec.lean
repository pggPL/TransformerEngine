-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import Metadata

namespace Softmax

inductive Kind where
  | plain | masked | upper | aligned

structure Flags where
  overwrite : Bool
  compiled : Bool
  grad : Bool
  dyBase : Bool
  yBase : Bool

structure Ops (T : Type) where
  fwd : Kind → T → Option T → T → T
  bwd : Kind → T → T → T → Bool → T
  emptyLike : T → Bool → T

end Softmax
