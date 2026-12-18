-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace SequentialGraphs

structure Cache where
  current : Bool
  saved : Option Bool
  deriving DecidableEq

inductive Edit where
  | assign (add : Bool)
  | index (add : Bool)
  | reset
  | call
  deriving DecidableEq

structure Result where
  out : Int
  side : Int
  dx : Int
  de : Option Int
  deriving DecidableEq

end SequentialGraphs
