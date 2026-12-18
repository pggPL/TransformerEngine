-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import GroupedCorrectness

namespace GroupedQueue
structure Flags where
  fuse : Bool
  first : Bool
  overwrite : Bool
end GroupedQueue
