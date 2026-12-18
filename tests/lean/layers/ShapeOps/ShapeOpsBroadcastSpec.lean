-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace ShapeBroadcast

structure Request where
  wideX : Bool
  wideE : Bool
  inPlace : Bool
  grouped : Bool
  compile : Bool
  gradX : Bool

inductive Outcome where
  | forwardError
  | backwardError
  | ok (wideY dx sumX sumE : Bool)
  deriving DecidableEq

end ShapeBroadcast
