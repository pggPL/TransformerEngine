-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import DPACorrectnessSpec

namespace DPAProof.Joint

structure Profile where
  bias : Bool
  offset : Bool
  maximum : Bool
  dropout : Bool
  tp : Bool
  dim : Bool
  groups : Bool
  miss : Bool

def dimensions : Dims := ⟨128, 128, 8, 4, 256, 256, 64, 64, .fp16, 0⟩

def flags (c : Profile) : Flags := ⟨c.bias, c.offset, c.maximum, true, c.dropout⟩

end DPAProof.Joint
