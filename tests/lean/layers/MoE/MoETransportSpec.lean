-- Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
--
-- See LICENSE for license information.

import MoECorrectnessSpec

namespace MoE.Transport
open MoE.Check

structure Packet where
  logical : Tensor
  data : Option Tensor
  scales : Option Tensor
  groups : Option Nat

structure Exchange where
  dispatch : Packet
  weights : Tensor
  combine : Tensor
  dx : Tensor
  dw : Tensor
  dy : Packet
  scaled : Bool
  dynamicRows : Bool

def grouped (d : Dims) (compressed : Bool) : Packet :=
  let shape := dense d "bf16" [d.slots, d.hidden]
  if compressed then
    ⟨shape, some (dense d "u8" [d.slots * d.hidden]),
     some (dense d "u8" [d.slots * (d.hidden / 32)]), some d.experts⟩
  else ⟨shape, none, none, none⟩

def expected (d : Dims) (eager send receive : Bool) : Exchange :=
  let source := dense d "bf16" [d.tokens,d.hidden]
  ⟨grouped d send, dense d "fp32" [d.slots], source, source,
   dense d "fp32" [d.tokens,d.topK], grouped d receive, send, eager⟩

end MoE.Transport
