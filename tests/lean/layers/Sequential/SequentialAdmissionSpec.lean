-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

namespace TESequential

inductive Edit where
  | update | add | append | extend | insert | pop | remove | reset | attr | delete
  deriving DecidableEq

inductive Key where
  | absent | objectKey | index | negative | plain | external | outOfRange | repeat | override
  deriving DecidableEq

end TESequential
