-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import NormScatter

namespace NormLinearManual

structure Request where
  manual : Bool
  pair : Bool
  rms : Bool
  returnNorm : Bool
  dw : Bool

inductive Status where
  | ok
  | presence
  | residual

end NormLinearManual
